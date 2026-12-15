"""Residual-stream CIFT primitives for generative vision-language and language models.

Implements the exact residual-stream interventions and readouts used in the paper's two VLM studies:

  MAIRA-2 (text-mediated chest-tube confound)
    - `ResidualErasure`: forward hooks projecting a rank-k span V out of selected transformer blocks
      (blocks 12, 16, 20, 24) from the confound-mention token onward.
    - `contrast_logodds`: teacher-forced polarity readout g = log P(pos | prefix) - log P(neg | prefix).
    - `relative_erasure_penalty` + `calibrate_random_unit`: squared erasure gap (g - g_edit)^2 / u^2
      normalized by random rank-k spans so target = 1 means relying on V no more than on a random span.

  CheXOne (prompt-driven invented prior comparisons during RL post-training)
    - `ResidualReset`: forward pre-hook resetting output-token coordinates along a unit history
      direction v_hist to their neutral-prompt mean (or amplifying / shifting a matched random vector).
    - `logsumexp_token_logodds` & `sequence_comparison_prob`: channel-level comparison-word readouts
      over reasoning and report spans.
    - `onesided_reset_penalty`: sum_ch relu(g - stopgrad(g_reset))^2 so training lowers excess log-odds
      toward the cue-free baseline without raising g_reset.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch

from .train import project_out


def random_orthonormal_basis(rank, width, device=None, dtype=torch.float32, generator=None):
    """Draw a uniformly random orthonormal (rank, width) row basis via double-precision QR."""
    raw = torch.randn(width, rank, generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw)
    return q.T.to(device=device, dtype=dtype)


def _to_mask(positions, batch, seq, device, decode_active=None):
    if positions is None:
        return torch.ones(batch, seq, dtype=torch.bool, device=device)
    if isinstance(positions, int):
        mask = torch.zeros(batch, seq, dtype=torch.bool, device=device)
        if seq == 1 and decode_active is not None:
            mask[:, 0] = decode_active.to(device=device, dtype=torch.bool)
        elif positions < seq:
            mask[:, max(positions, 0):] = True
        return mask
    pos = torch.as_tensor(positions, dtype=torch.bool, device=device)
    if pos.ndim == 1:
        pos = pos[None].expand(batch, -1)
    if pos.shape[1] != seq:
        if decode_active is not None:
            return decode_active.to(device=device, dtype=torch.bool)[:, None].expand(batch, seq)
        if seq == 1:
            return pos[:, -1:].expand(batch, 1)
        raise ValueError(f'positions length {pos.shape[1]} does not match sequence length {seq}')
    return pos


class ResidualErasure:
    """Context manager projecting confound spans out of chosen transformer blocks' output residuals.

    Parameters
    ----------
    blocks : Sequence[nn.Module] | None
        Indexable transformer blocks when `spans` is keyed by integer block indices. Pass `None` if
        `spans` maps `nn.Module` instances directly to their span tensors.
    spans : Mapping[int | nn.Module, Tensor]
        Orthonormal span `(k, d)` or unit direction `(d,)` per block.
    positions : Tensor | int | None
        Boolean mask `(batch, seq)` or `(seq,)` marking token positions to edit (e.g. from the token
        completing a chest-tube phrase onward), an integer start position, or `None` for all positions.
    decode_active : Tensor | None
        Optional `(batch,)` boolean tensor used during cached single-token autoregressive decoding.
    """

    def __init__(self, blocks, spans: Mapping, positions=None, decode_active=None):
        self.blocks = blocks
        self.spans = dict(spans)
        self.positions = positions
        self.decode_active = decode_active
        self._handles = []

    def _resolve(self, key):
        if isinstance(key, torch.nn.Module):
            return key
        if self.blocks is None:
            raise ValueError('blocks must be provided when spans are keyed by integer index')
        return self.blocks[key]

    def _make_hook(self, V):
        def hook(module, args, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            if h.ndim != 3:
                return out
            mask = _to_mask(self.positions, h.shape[0], h.shape[1], h.device, self.decode_active)
            basis = V.to(device=h.device, dtype=h.dtype)
            edited = torch.where(mask[..., None], project_out(h, basis), h)
            return (edited,) + out[1:] if is_tuple else edited
        return hook

    def __enter__(self):
        for key, V in self.spans.items():
            mod = self._resolve(key)
            self._handles.append(mod.register_forward_hook(self._make_hook(V)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()


class ResidualReset:
    """Context manager resetting, amplifying, or shifting a direction at a transformer block's input.

    Matches CheXOne's layer-24 history-direction interventions (Methods, "Prompt cue and history
    direction"):
      - `mode='reset'`: sets each edited token's coordinate along `direction` v to `neutral_mean`.
      - `mode='amplify'`: sets each edited token's coordinate to `neutral_mean + scale * (mean_c - neutral_mean)`,
        pushing the film away from the neutral mean by `scale` times its displacement (default `scale=2.0`).
      - `mode='shift'`: adds `shift * v` along `direction` (used for matched random-direction controls).

    After a forward pass, `self.last_mean_coord` records the pre-edit mean coordinate along `direction`
    over the edited positions so a matched random-direction control can apply `shift = neutral_mean - last_mean_coord`.
    It is `None` when the current forward has no edited positions.

    For integer `start`, `decode=False` treats the current sequence as a prompt or teacher-forced
    sequence and edits only positions at or after `start`; `decode=True` treats it as a cached
    output-only sequence and edits all its tokens. Set `reset.decode` before each forward when a
    context spans both prefill and cached generation. The default `decode=None` retains length-based
    inference for prompts longer than one token. A one-token sequence with `start=1` is ambiguous
    and requires an explicit flag. No call-count state is inferred, so repeated prefills are safe.
    """

    def __init__(self, block, direction, neutral_mean=0.0, start=0, mode='reset', scale=2.0, shift=None,
                 *, decode=None):
        if mode not in ('reset', 'amplify', 'shift'):
            raise ValueError("mode must be 'reset', 'amplify', or 'shift'")
        self.block = block
        v = torch.as_tensor(direction, dtype=torch.float32)
        self.V = v[None] if v.ndim == 1 else v
        self.neutral_mean = torch.as_tensor(neutral_mean, dtype=torch.float32).reshape(-1)
        self.start = start
        self.decode = decode
        self.mode = mode
        self.scale = float(scale)
        self.shift = None if shift is None else torch.as_tensor(shift, dtype=torch.float32).reshape(-1)
        self.last_mean_coord = None
        self._handle = None

    def _edit_tensor(self, h):
        self.last_mean_coord = None
        start = self.start
        if self.decode is not None and not isinstance(self.decode, bool):
            raise ValueError('decode must be True, False, or None')
        if self.decode is not None and not isinstance(start, int):
            raise ValueError('decode is only supported with an integer start; use a token mask otherwise')
        if isinstance(start, int):
            seq = h.shape[1]
            if self.decode is None and seq == start == 1:
                raise ValueError('start=1 with one token is ambiguous: set decode=False for prompt prefill '
                                 'or decode=True for cached output tokens')
            if self.decode is True or (self.decode is None and seq == 1 and start > 1):
                # Explicit cached output-only pass, or legacy long-prompt single-token inference.
                start = 0
            if seq <= start:
                # Prompt prefill (including short partial prefills) has no output tokens yet.
                return h
            x = h[:, start:].float()
            V = self.V.to(device=h.device, dtype=torch.float32)
            mu = self.neutral_mean.to(device=h.device, dtype=torch.float32)
            coord = x @ V.T                                    # (batch, t_edit, k)
            mean_c = coord.mean(dim=1, keepdim=True)           # (batch, 1, k)
            self.last_mean_coord = mean_c.detach().mean(dim=(0, 1))
            if self.mode == 'reset':
                x_new = x - (coord - mu) @ V
            elif self.mode == 'amplify':
                target = mu + self.scale * (mean_c - mu)
                x_new = x - (coord - target) @ V
            else:
                delta = torch.zeros_like(mu) if self.shift is None else self.shift.to(device=h.device, dtype=torch.float32)
                x_new = x + delta @ V
            out = h.clone()
            out[:, start:] = x_new.to(h.dtype)
            return out

        mask = _to_mask(start, h.shape[0], h.shape[1], h.device)
        V = self.V.to(device=h.device, dtype=torch.float32)
        mu = self.neutral_mean.to(device=h.device, dtype=torch.float32)
        x = h.float()
        coord = x @ V.T
        if mask.any():
            self.last_mean_coord = coord[mask].detach().mean(dim=0)
        if self.mode == 'reset':
            x_new = x - (coord - mu) @ V
        elif self.mode == 'amplify':
            denom = mask.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1)
            mean_c = (coord * mask[..., None]).sum(dim=1, keepdim=True) / denom
            target = mu + self.scale * (mean_c - mu)
            x_new = x - (coord - target) @ V
        else:
            delta = torch.zeros_like(mu) if self.shift is None else self.shift.to(device=h.device, dtype=torch.float32)
            x_new = x + delta @ V
        return torch.where(mask[..., None], x_new.to(h.dtype), h)

    def _hook(self, module, args, kwargs):
        if 'hidden_states' in kwargs:
            kwargs = dict(kwargs, hidden_states=self._edit_tensor(kwargs['hidden_states']))
            return args, kwargs
        return (self._edit_tensor(args[0]),) + tuple(args[1:]), kwargs

    def __enter__(self):
        self._handle = self.block.register_forward_pre_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def contrast_logodds(log_probs_pos, log_probs_neg):
    """Polarity readout g = log P(positive | prefix) - log P(negative | prefix), as in MAIRA-2."""
    return log_probs_pos - log_probs_neg


def logsumexp_token_logodds(logits, token_ids, start=0, end=None):
    """Log-sum-exp of per-position log-odds that the next token belongs to `token_ids` (CheXOne's g).

    `logits`: (seq, vocab) or (batch, seq, vocab). `token_ids`: 1-d sequence or tensor of vocab ids.
    """
    squeeze = logits.ndim == 2
    x = logits[None] if squeeze else logits
    ids = torch.as_tensor(list(token_ids) if not torch.is_tensor(token_ids) else token_ids,
                          dtype=torch.long, device=x.device)
    seg = x[:, start:end].float()
    log_p = seg.log_softmax(-1).index_select(-1, ids).logsumexp(-1)
    log_1mp = torch.log1p(-log_p.exp().clamp(max=1.0 - 1e-6))
    g = (log_p - log_1mp).logsumexp(-1)
    return g[0] if squeeze else g


def sequence_comparison_prob(logits, token_ids, start=0, end=None):
    """Noisy-OR probability 1 - prod_t (1 - p_t) that at least one position begins a target word."""
    squeeze = logits.ndim == 2
    x = logits[None] if squeeze else logits
    ids = torch.as_tensor(list(token_ids) if not torch.is_tensor(token_ids) else token_ids,
                          dtype=torch.long, device=x.device)
    seg = x[:, start:end].float()
    log_p = seg.log_softmax(-1).index_select(-1, ids).logsumexp(-1)
    log_none = torch.log1p(-log_p.exp().clamp(max=1.0 - 1e-6)).sum(-1)
    prob = -torch.expm1(log_none)
    return prob[0] if squeeze else prob


def relative_erasure_penalty(g_unedit, g_edit, unit=1.0):
    """Relative squared erasure penalty: E[((g_unedit - g_edit) / unit)^2].

    Gradients flow through both `g_unedit` and `g_edit`. When `unit` is calibrated by
    `calibrate_random_unit`, a value of 1 means the readout leans on V no more than on a random span.
    """
    return ((g_unedit - g_edit) / float(unit)).square().mean()


@torch.no_grad()
def calibrate_random_unit(readout_fn, block_keys: Sequence, width: int, rank: int,
                          draws=4, seed=0, device=None):
    """RMS gap sqrt(E[(g_base - g_rand)^2]) over random orthonormal rank-`rank` spans at `block_keys`.

    `readout_fn(spans)` takes `{key: V}` (or `None` for the unedited base readout) and returns a
    scalar or 1-d tensor of readouts.
    """
    gen = torch.Generator().manual_seed(seed)
    g_base = readout_fn(None).detach().float()
    sq = []
    for _ in range(draws):
        spans = {k: random_orthonormal_basis(rank, width, device=device, generator=gen) for k in block_keys}
        gap = g_base - readout_fn(spans).detach().float()
        sq.append(gap.square().reshape(-1))
    return math.sqrt(float(torch.cat(sq).mean()) + 1e-12)


def onesided_reset_penalty(g_unedit, g_reset, unit=1.0):
    """One-sided reliance penalty sum_ch relu(g_ch - stopgrad(g_reset_ch))^2 / unit^2 (CheXOne).

    Accepts either a pair of tensors or mappings `{channel: tensor}` (e.g. reasoning and report).
    Stopping the gradient on `g_reset` ensures training reduces excess log-odds toward the cue-free
    baseline rather than elevating the baseline.
    """
    denom = float(unit) ** 2
    if isinstance(g_unedit, Mapping):
        terms = [torch.relu(g_unedit[k] - g_reset[k].detach()).square().mean() for k in g_unedit]
        return sum(terms) / denom
    return torch.relu(g_unedit - g_reset.detach()).square().mean() / denom
