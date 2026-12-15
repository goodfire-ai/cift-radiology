"""Residual-stream CIFT in a tiny causal Transformer (CPU demo, runs in a few seconds).

Demonstrates both VLM mechanisms from the paper without downloading multi-billion-parameter weights:

  1. MAIRA-2 style multi-block erasure + DualRate:
     - Estimate a rank-4 DoM-SVD span V from counterfactual token swaps (`counterfactual_dom_svd`).
     - Calibrate random-span RMS unit u (`calibrate_random_unit`) so target = 1 means relying on V
       no more than on a random subspace.
     - Fine-tune with `ResidualErasure` + `relative_erasure_penalty` + `DualRate`, driving reliance on
       the confound mention down while keeping next-token task loss intact.

  2. CheXOne style prompt-contrast reset + one-sided penalty:
     - Estimate a unit prompt-shift direction v_hist and neutral-prompt baseline coordinate
       (`prompt_contrast_direction`) from paired history vs. neutral prompt activations.
     - Apply `ResidualReset` to read the cue-free baseline log-odds (`logsumexp_token_logodds`), and
       penalize excess comparison log-odds via `onesided_reset_penalty`.

    python examples/residual_vlm.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from cift import (
    DualRate,
    ResidualErasure,
    ResidualReset,
    calibrate_random_unit,
    contrast_logodds,
    counterfactual_dom_svd,
    logsumexp_token_logodds,
    onesided_reset_penalty,
    prompt_contrast_direction,
    relative_erasure_penalty,
    sequence_comparison_prob,
)


class TinyCausalBlock(nn.Module):
    """Minimal causal self-attention + MLP transformer block."""

    def __init__(self, width, heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(2 * width, width)

    def forward(self, x):
        t = x.shape[1]
        causal = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class TinyLM(nn.Module):
    """Minimal causal Transformer exposing `.blocks` and returning `(logits, hidden_states)`."""

    def __init__(self, vocab=32, width=32, depth=4, max_len=16):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(max_len, width)
        self.blocks = nn.ModuleList([TinyCausalBlock(width) for _ in range(depth)])
        self.head = nn.Linear(width, vocab)

    def forward(self, ids, return_hidden=False):
        pos = torch.arange(ids.shape[1], device=ids.device)[None]
        h = self.embed(ids) + self.pos(pos)
        hs = [h]
        for blk in self.blocks:
            h = blk(h)
            hs.append(h)
        logits = self.head(h)
        return (logits, hs) if return_hidden else logits


def demo_maira_style():
    """Text-mediated confound: token 1 ('chest tube') biases logit(pos=3) - logit(neg=4) at the last token."""
    torch.manual_seed(0)
    model = TinyLM(vocab=32, width=32, depth=4)
    TUBE, SWAP_A, SWAP_B, POS, NEG = 1, 5, 6, 3, 4
    base_ids = torch.randint(7, 30, (48, 6))
    orig = base_ids.clone(); orig[:, 1] = TUBE
    swap_a = base_ids.clone(); swap_a[:, 1] = SWAP_A
    swap_b = base_ids.clone(); swap_b[:, 1] = SWAP_B

    # Pretrain briefly so the model acquires the spurious tube -> POS shortcut via attention.
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2)
    targets_pos = torch.full((len(orig),), POS, dtype=torch.long)
    targets_neg = torch.full((len(orig),), NEG, dtype=torch.long)
    for _ in range(40):
        loss = (F.cross_entropy(model(orig)[:, -1], targets_pos)
                + 0.5 * F.cross_entropy(model(swap_a)[:, -1], targets_neg)
                + 0.5 * F.cross_entropy(model(swap_b)[:, -1], targets_neg))
        opt.zero_grad(); loss.backward(); opt.step()

    # 1. Estimate rank-4 DoM-SVD span at blocks 1 and 2 from counterfactual swaps.
    layers = (1, 2)
    with torch.no_grad():
        _, hs_o = model(orig, return_hidden=True)
        _, hs_a = model(swap_a, return_hidden=True)
        _, hs_b = model(swap_b, return_hidden=True)
    group_ids = torch.cat([torch.arange(len(orig)), torch.arange(len(orig))])
    spans = {}
    for L in layers:
        o_act = torch.cat([hs_o[L + 1][:, -1], hs_o[L + 1][:, -1]], 0)
        s_act = torch.cat([hs_a[L + 1][:, -1], hs_b[L + 1][:, -1]], 0)
        spans[L] = counterfactual_dom_svd(o_act, s_act, group_ids=group_ids, rank=4)

    def readout(ids, edit_spans=None):
        if edit_spans is None:
            logits = model(ids)[:, -1]
        else:
            with ResidualErasure(model.blocks, edit_spans, positions=1):
                logits = model(ids)[:, -1]
        lp = logits.log_softmax(-1)
        return contrast_logodds(lp[:, POS], lp[:, NEG])

    # 2. Calibrate random-span RMS unit u once on the starting model.
    unit = calibrate_random_unit(lambda sp: readout(orig[:16], sp), layers, width=32, rank=4, draws=4, seed=0)
    with torch.no_grad():
        before_rel = float(relative_erasure_penalty(readout(orig), readout(orig, spans), unit))

    # 3. Fine-tune with DualRate driving the relative erasure penalty toward target = 1.0.
    dual = DualRate(target=1.0, lr=0.25, start=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    neutral_ids = torch.randint(7, 30, (48, 6))
    neutral_tgt = torch.randint(7, 30, (48,))
    params = list(model.parameters())
    for _ in range(40):
        task_loss = F.cross_entropy(model(neutral_ids)[:, -1], neutral_tgt)
        pen = relative_erasure_penalty(readout(orig), readout(orig, spans), unit)
        dual.step(task_loss, pen, params, opt, clip_norm=1.0)

    with torch.no_grad():
        after_rel = float(relative_erasure_penalty(readout(orig), readout(orig, spans), unit))
    print(f'[MAIRA-2 style] relative erasure penalty: {before_rel:.2f} -> {after_rel:.2f} '
          f'(target 1.00, final lam={dual.lam:.3g})')


def demo_chexone_style():
    """Prompt-driven confound: history prompt token 2 triggers comparison tokens {8, 9} in output."""
    torch.manual_seed(1)
    model = TinyLM(vocab=32, width=32, depth=4)
    HIST_TOK, NEUT_TOK, COMP_WORDS = 2, 3, [8, 9]
    body = torch.randint(10, 30, (40, 5))
    hist_seq = torch.cat([torch.full((40, 1), HIST_TOK), body], 1)
    neut_seq = torch.cat([torch.full((40, 1), NEUT_TOK), body], 1)

    # Pretrain briefly so the history prompt triggers comparison tokens in output positions [1:].
    opt = torch.optim.AdamW(model.parameters(), lr=2e-2)
    for _ in range(40):
        loss = (F.cross_entropy(model(hist_seq)[:, 2], torch.full((40,), COMP_WORDS[0]))
                + F.cross_entropy(model(neut_seq)[:, 2], torch.full((40,), 12)))
        opt.zero_grad(); loss.backward(); opt.step()

    # 1. Estimate v_hist and neutral baseline coordinate entering block 2.
    with torch.no_grad():
        _, hs_h = model(hist_seq, return_hidden=True)
        _, hs_n = model(neut_seq, return_hidden=True)
    v_hist, mu_neutral = prompt_contrast_direction(hs_h[2][:, 1:].mean(1), hs_n[2][:, 1:].mean(1))

    def comp_prob(ids, mode=None):
        with torch.no_grad():
            if mode is None:
                logits = model(ids)
            else:
                with ResidualReset(model.blocks[2], v_hist, mu_neutral, start=1, mode=mode):
                    logits = model(ids)
            return float(sequence_comparison_prob(logits, COMP_WORDS, start=1).mean())

    p_before = comp_prob(hist_seq)
    p_reset = comp_prob(hist_seq, mode='reset')
    p_amp = comp_prob(hist_seq, mode='amplify')

    # 2. Fine-tune with CheXOne's one-sided reset penalty relu(g - stopgrad(g_reset))^2.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(40):
        with torch.no_grad():
            with ResidualReset(model.blocks[2], v_hist, mu_neutral, start=1, mode='reset'):
                g_reset = logsumexp_token_logodds(model(hist_seq), COMP_WORDS, start=1)
        g_hist = logsumexp_token_logodds(model(hist_seq), COMP_WORDS, start=1)
        task_loss = F.cross_entropy(model(neut_seq)[:, 2], torch.full((40,), 12))
        loss = task_loss + 0.5 * onesided_reset_penalty(g_hist, g_reset)
        opt.zero_grad(); loss.backward(); opt.step()

    p_after = comp_prob(hist_seq)
    print(f'[CheXOne style] P(compares | history prompt): before={p_before:.3f}  '
          f'inference reset={p_reset:.3f}  amplify={p_amp:.3f}  after CIFT={p_after:.3f}')


if __name__ == '__main__':
    demo_maira_style()
    demo_chexone_style()
