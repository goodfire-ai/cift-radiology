import numpy as np
import torch

from cift import attribution as A
from cift import directions as D


def test_lowpass_preserves_constant_map_and_smooths_checkerboard():
    const = torch.full((1, 1, 8, 8), 3.0)
    assert torch.allclose(A.lowpass(const, radius=2), const, atol=1e-5)

    yy, xx = torch.meshgrid(torch.arange(8), torch.arange(8), indexing='ij')
    checker = (((yy + xx) % 2) * 2.0 - 1.0)[None, None]
    smoothed = A.lowpass(checker, radius=1)
    assert float(smoothed.abs().max()) < 0.2


def test_confound_readout_scales_to_unit_validation_spread():
    rng = np.random.default_rng(2)
    n, d = 1000, 12
    T = rng.integers(0, 2, n)
    C = np.where(rng.random(n) < 0.8, T, 1 - T)
    X = rng.standard_normal((n, d)).astype(np.float32) * 3.0 + 5.0
    X[:, 1] += 4.0 * (2 * C - 1)
    dirs = D.fit_directions(X, T, C)

    class _Stub:
        directions = dirs

    [(w, b)] = A.confound_readout(_Stub(), X, variant='plain')
    scores = torch.as_tensor(X) @ w + b
    assert abs(float(scores.std()) - 1.0) < 1e-4


def test_gradcam_zero_patches_masks_high_norm_corners():
    torch.manual_seed(0)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mix = torch.nn.Linear(4, 4)

        def forward(self, x):
            return x + self.mix(x)

    block = Block()
    tokens = torch.randn(2, 1 + 9, 4)
    tokens[:, 1] *= 50.0  # artificial high-norm top-left corner
    with A.TokenTap(block) as tap:
        h = block(tokens)
    feature = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
    out = A.maps(feature, tap.leaf, [(torch.ones(8), torch.zeros(()))], prefix=1, grid=3,
                 zero_patches=((0, 0), (0, -1)))
    assert float(out['gradcam'][:, 0, 0].abs().max()) == 0.0
    assert float(out['gradcam'][:, 0, -1].abs().max()) == 0.0
