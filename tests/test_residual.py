import math

import pytest
import torch
import torch.nn as nn

from cift import residual as R


class _LinearBlock(nn.Module):
    def __init__(self, d, tuple_out=False):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.proj.weight)
        self.tuple_out = tuple_out

    def forward(self, hidden_states):
        out = self.proj(hidden_states)
        return (out, None) if self.tuple_out else out


class _ToyStack(nn.Module):
    def __init__(self, d=12, depth=3, tuple_out=False):
        super().__init__()
        self.blocks = nn.ModuleList([_LinearBlock(d, tuple_out=tuple_out) for _ in range(depth)])

    def forward(self, x):
        h = x
        for blk in self.blocks:
            out = blk(h)
            h = out[0] if isinstance(out, tuple) else out
        return h


def test_residual_erasure_projects_out_selected_positions_and_preserves_grad():
    torch.manual_seed(0)
    d = 12
    model = _ToyStack(d=d, depth=3, tuple_out=True)
    V = R.random_orthonormal_basis(3, d)
    x = torch.randn(4, 6, d, requires_grad=True)
    pos = torch.zeros(4, 6, dtype=torch.bool)
    pos[:, 3:] = True

    with R.ResidualErasure(model.blocks, {1: V}, positions=pos):
        out = model(x)

    # Edited positions have zero projection onto V; untouched positions remain identical to x.
    assert torch.allclose(out[:, :3], x[:, :3], atol=1e-5)
    assert torch.allclose(out[:, 3:] @ V.T, torch.zeros(4, 3, 3), atol=1e-5)

    # Gradients flow cleanly through the hook.
    out.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_residual_reset_amplify_and_shift():
    torch.manual_seed(1)
    d = 10
    model = _ToyStack(d=d, depth=2, tuple_out=False)
    v = torch.zeros(d); v[2] = 1.0
    x = torch.randn(3, 5, d)
    x[:, 2:, 2] = 4.0  # pre-edit coordinate along v on output positions [2:] is 4.0

    # Reset sets coordinate along v on [2:] to neutral_mean = 1.0.
    reset = R.ResidualReset(model.blocks[1], v, neutral_mean=1.0, start=2, mode='reset')
    with reset:
        out_reset = model(x)
    assert torch.allclose(out_reset[:, :2], x[:, :2], atol=1e-5)
    assert torch.allclose(out_reset[:, 2:, 2], torch.full((3, 3), 1.0), atol=1e-5)
    assert float(reset.last_mean_coord.item()) == pytest.approx(4.0, abs=1e-5)

    # Amplify sets coordinate to mu + 2 * (mean_c - mu) = 1.0 + 2 * (4.0 - 1.0) = 7.0.
    with R.ResidualReset(model.blocks[1], v, neutral_mean=1.0, start=2, mode='amplify', scale=2.0):
        out_amp = model(x)
    assert torch.allclose(out_amp[:, 2:, 2], torch.full((3, 3), 7.0), atol=1e-5)

    # Matched random-direction shift moves another unit direction by the exact same displacement.
    r = torch.zeros(d); r[5] = 1.0
    shift = 1.0 - reset.last_mean_coord  # -3.0
    with R.ResidualReset(model.blocks[1], r, start=2, mode='shift', shift=shift):
        out_shift = model(x)
    assert torch.allclose(out_shift[:, 2:, 5] - x[:, 2:, 5], torch.full((3, 3), -3.0), atol=1e-5)


def test_residual_reset_prefill_leaves_prompt_untouched_and_cached_decode_edits_output():
    torch.manual_seed(2)
    d = 8
    model = _ToyStack(d=d, depth=2, tuple_out=False)
    v = torch.zeros(d); v[1] = 1.0
    prompt_len = 5
    prompt = torch.randn(2, prompt_len, d)
    prompt[:, :, 1] = 3.0

    # Initial prompt prefill pass (seq == start): must leave every prompt token untouched!
    with R.ResidualReset(model.blocks[1], v, neutral_mean=0.0, start=prompt_len, mode='reset'):
        prefill_out = model(prompt)
    assert torch.allclose(prefill_out, prompt, atol=1e-6)

    # Cached single-token autoregressive decode step (seq == 1, start > 0): must edit the decoded token.
    dec_tok = torch.randn(2, 1, d)
    dec_tok[:, :, 1] = 3.0
    with R.ResidualReset(model.blocks[1], v, neutral_mean=0.5, start=prompt_len, mode='reset'):
        dec_out = model(dec_tok)
    assert torch.allclose(dec_out[:, :, 1], torch.full((2, 1), 0.5), atol=1e-6)

    # Short non-decode sequence (1 < seq < start): left untouched.
    short = torch.randn(2, 3, d)
    short[:, :, 1] = 3.0
    with R.ResidualReset(model.blocks[1], v, neutral_mean=0.0, start=prompt_len, mode='reset'):
        short_out = model(short)
    assert torch.allclose(short_out, short, atol=1e-6)


@pytest.mark.parametrize('mode, expected, gradient', [
    ('reset', 0.5, 0.0), ('amplify', 5.5, 2.0), ('shift', 1.0, 1.0),
])
def test_residual_reset_one_token_prompt_and_explicit_cached_decode(mode, expected, gradient):
    block = _LinearBlock(2)
    token = torch.tensor([[[3.0, 7.0]]], requires_grad=True)
    with R.ResidualReset(block, [1.0, 0.0], neutral_mean=0.5, start=1, mode=mode,
                         scale=2.0, shift=-2.0, decode=False) as intervention:
        # Repeated independent prefills must not implicitly advance a decoding state.
        assert torch.equal(block(hidden_states=token), token)
        assert torch.equal(block(token), token)
        assert intervention.last_mean_coord is None
        intervention.decode = True
        decoded = block(hidden_states=token)
        assert decoded[0, 0, 0].item() == pytest.approx(expected)
        assert decoded[0, 0, 1].item() == pytest.approx(7.0)
        assert intervention.last_mean_coord.item() == pytest.approx(3.0)
        assert torch.equal(block(token), decoded)
        intervention.decode = False
        assert torch.equal(block(hidden_states=token), token)
        assert intervention.last_mean_coord is None
    # Hook removal and gradients both work when the decode mode changes in one context.
    assert torch.equal(block(token), token)
    decoded.sum().backward()
    assert torch.allclose(token.grad, torch.tensor([[[gradient, 1.0]]]))


def test_residual_reset_ambiguous_one_token_sequence_requires_explicit_mode():
    block = _LinearBlock(2)
    token = torch.tensor([[[3.0, 7.0]]])
    with pytest.raises(ValueError, match='decode=False.*decode=True'):
        with R.ResidualReset(block, [1.0, 0.0], start=1):
            block(token)
    assert torch.equal(block(token), token)


def test_residual_reset_explicit_prefill_teacher_forcing_and_decode_chunks():
    block = _LinearBlock(2)
    tokens = torch.tensor([[[3.0, 7.0]]]).expand(2, 8, 2).clone()
    with R.ResidualReset(block, [1.0, 0.0], start=5, decode=False) as intervention:
        # An explicit prefill can contain even a single token without being mistaken for decode.
        assert torch.equal(block(tokens[:, :1]), tokens[:, :1])
        assert torch.equal(block(tokens[:, :5]), tokens[:, :5])
        teacher_forced = block(tokens)
        assert torch.equal(teacher_forced[:, :5], tokens[:, :5])
        assert torch.equal(teacher_forced[:, 5:, 0], torch.zeros(2, 3))
        intervention.decode = True
        # A cached chunk can contain several new output tokens, all of which should be edited.
        chunk = block(tokens[:, :3])
        assert torch.equal(chunk[:, :, 0], torch.zeros(2, 3))
        assert torch.equal(chunk[:, :, 1], tokens[:, :3, 1])


def test_logsumexp_and_noisy_or_readouts_match_closed_form():
    # Construct logits where token 0 has exact probability p = 0.2 at every position of length T = 3.
    vocab = 5
    p = 0.2
    # p = exp(a) / (exp(a) + (vocab - 1)) -> exp(a) = (vocab - 1) * p / (1 - p) = 4 * 0.25 = 1 -> a = 0!
    logits = torch.zeros(3, vocab)
    g = R.logsumexp_token_logodds(logits, [0], start=0)
    expected_g = math.log(3 * (p / (1.0 - p)))
    assert float(g) == pytest.approx(expected_g, abs=1e-5)

    prob = R.sequence_comparison_prob(logits, [0], start=0)
    expected_prob = 1.0 - (1.0 - p) ** 3
    assert float(prob) == pytest.approx(expected_prob, abs=1e-5)


def test_onesided_reset_penalty_stops_gradient_on_reset_and_ignores_below_baseline():
    g_u = torch.tensor([2.0, -1.0], requires_grad=True)
    g_r = torch.tensor([0.5, 0.5], requires_grad=True)
    pen = R.onesided_reset_penalty(g_u, g_r)
    # Row 0: relu(2.0 - 0.5)^2 = 2.25; Row 1: relu(-1.5)^2 = 0 -> mean = 1.125
    assert float(pen.detach()) == pytest.approx(1.125, abs=1e-6)
    pen.backward()
    assert g_u.grad[0].item() > 0 and g_u.grad[1].item() == 0.0
    assert g_r.grad is None

    # Dict of channels sums across channels (e.g. report + reasoning).
    g_dict_u = {'report': torch.tensor([2.0]), 'reasoning': torch.tensor([3.0])}
    g_dict_r = {'report': torch.tensor([1.0]), 'reasoning': torch.tensor([1.0])}
    assert float(R.onesided_reset_penalty(g_dict_u, g_dict_r)) == pytest.approx(1.0 ** 2 + 2.0 ** 2, abs=1e-6)


def test_calibrate_random_unit_and_relative_erasure_penalty():
    torch.manual_seed(0)
    d = 16
    w = torch.randn(d)
    x = torch.randn(20, d)

    def readout_fn(spans):
        if spans is None:
            return x @ w
        V = spans[0]
        return (x - (x @ V.T) @ V) @ w

    unit = R.calibrate_random_unit(readout_fn, [0], width=d, rank=2, draws=8, seed=0)
    assert unit > 0
    # Relative penalty on a fresh random span should be O(1); on w itself it should be >> 1.
    w_unit = (w / w.norm())[None]
    rel_w = float(R.relative_erasure_penalty(readout_fn(None), readout_fn({0: w_unit}), unit))
    assert rel_w > 2.0
