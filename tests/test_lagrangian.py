import math

import pytest
import torch

from cift.lagrangian import DualRate, gradient_norm, inverse_softplus, softplus


def test_softplus_roundtrip_and_overflow_safety():
    for x in (1e-4, 1e-2, 0.5, 5.0, 40.0):
        assert softplus(inverse_softplus(x)) == pytest.approx(x, rel=1e-6)
    assert softplus(100.0) == 100.0
    assert inverse_softplus(100.0) == 100.0


def test_dual_rate_scales_by_gradient_norm_and_ascends_or_decays():
    w = torch.nn.Parameter(torch.tensor([3.0, -2.0]))
    opt = torch.optim.SGD([w], lr=0.05)
    dual = DualRate(target=1.0, lr=0.2, start=0.1, ema=0.0)

    # Violation: P = 10 > target = 1 -> kappa rises.
    task = (w[0] - 1.0).pow(2)
    pen = 10.0 * w[1].pow(2)
    k0 = dual.kappa
    lam = dual.step(task, pen, [w], opt)
    assert lam > 0
    assert dual.kappa > k0
    assert len(dual.history) == 1

    # Satisfied: P = 0.01 < target = 1 -> kappa decays.
    dual2 = DualRate(target=1.0, lr=0.2, start=1.0, ema=0.0)
    k_start = dual2.kappa
    task2 = (w[0] - 1.0).pow(2)
    pen2 = 0.001 * w[1].pow(2)
    dual2.step(task2, pen2, [w], opt)
    assert dual2.kappa < k_start
    assert dual2.satisfied()


def test_dual_rate_combine_matches_manual_and_respects_floor():
    p = torch.nn.Parameter(torch.zeros(4))
    dual = DualRate(target=1.0, lr=0.5, start=0.01, ema=0.0, floor=0.01)
    t_grad = torch.tensor([3.0, 4.0, 0.0, 0.0])       # norm = 5
    p_grad = torch.tensor([0.0, 0.0, 0.0, 2.0])       # norm = 2
    assert float(gradient_norm([t_grad])) == pytest.approx(5.0)
    lam = dual.combine([p], [t_grad], [p_grad], pen_value=1e-4)
    # ratio = 5 / 2 = 2.5, kappa_start = 0.01 -> lam = 0.025
    assert lam == pytest.approx(0.025, rel=1e-5)
    assert torch.allclose(p.grad, t_grad + lam * p_grad, atol=1e-6)
    # Floor prevents kappa from dropping below 0.01 despite tiny penalty.
    assert dual.kappa >= 0.01 - 1e-8
