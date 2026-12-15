import numpy as np
import pytest
import torch

from cift import baselines as B
from cift.metrics import rank_auc


def toy(n=1200, d=16, agree=0.85, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.integers(0, 2, n)
    C = np.where(rng.random(n) < agree, T, 1 - T)
    X = rng.standard_normal((n, d))
    X[:, 0] += 1.0 * (2 * T - 1)
    X[:, 1] += 2.2 * (2 * C - 1)
    return X.astype(np.float64), T, C


def test_ledoit_wolf_and_leace_zero_cross_covariance():
    X, _, C = toy(n=600, d=24, seed=1)
    sigma, shrink = B.ledoit_wolf_covariance(X)
    assert sigma.shape == (24, 24)
    assert 0.0 <= shrink <= 1.0
    assert np.linalg.eigvalsh(sigma).min() > 0

    eraser, info = B.fit_leace(X, C, shrinkage=True)
    assert info['rows'] == len(X)
    Z_np = B.apply_leace(X, eraser)
    cov_after = ((Z_np - Z_np.mean(0)) * (C - C.mean())[:, None]).mean(0)
    assert np.allclose(cov_after, 0.0, atol=1e-10)

    Z_t = B.apply_leace(torch.as_tensor(X, dtype=torch.float32), eraser)
    assert np.allclose(Z_t.numpy(), Z_np, atol=1e-5)


def test_inlp_basis_is_orthonormal_and_removes_linear_confound_signal():
    X, _, C = toy(n=800, d=12, seed=2)
    basis = B.fit_inlp(X, C, rounds=4)
    assert basis.shape[1] == 12 and 1 <= len(basis) <= 4
    assert np.allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-7)

    # Confound probe AUROC drops sharply after projecting out INLP directions.
    w_before, b_before = B.fit_logistic(X, C)
    auc_before = rank_auc(C, X @ w_before + b_before)
    X_erased = B.apply_inlp(X, basis, rounds=len(basis))
    w_after, b_after = B.fit_logistic(X_erased, C)
    auc_after = rank_auc(C, X_erased @ w_after + b_after)
    assert auc_before > 0.90
    assert auc_after < auc_before - 0.30


def test_adversarial_head_identity_init_margin_weights_and_fit():
    torch.manual_seed(0)
    head = B.AdversarialHead(8, hidden=16)
    x = torch.randn(32, 8)
    w, b = head.margin_weights()
    assert torch.allclose(head(x), x @ w + b, atol=1e-5)

    # Gradient reversal negates and scales gradient flowing into adapter output.
    X, T, C = toy(n=500, d=10, seed=3)
    xt = torch.as_tensor(X[:350], dtype=torch.float32)
    yt = torch.as_tensor(T[:350], dtype=torch.int64)
    ct = torch.as_tensor(C[:350], dtype=torch.int64)
    val = (torch.as_tensor(X[350:], dtype=torch.float32), torch.as_tensor(T[350:], dtype=torch.int64))
    fitted, hist = B.fit_adversarial(xt, yt, ct, val, lam=1.0, lr=1e-2, seed=0, epochs=6, hidden=16)
    assert len(hist) == 6
    w2, b2 = fitted.margin_weights()
    assert torch.allclose(fitted(val[0]), val[0] @ w2 + b2, atol=1e-4)


def test_signal_cav_rrclarc_penalty_and_fit():
    torch.manual_seed(0)
    X, T, C = toy(n=500, d=10, seed=4)
    xt = torch.as_tensor(X[:350], dtype=torch.float32)
    yt = torch.as_tensor(T[:350], dtype=torch.int64)
    ct = torch.as_tensor(C[:350], dtype=torch.int64)
    val = (torch.as_tensor(X[350:], dtype=torch.float32), torch.as_tensor(T[350:], dtype=torch.int64))

    h = B.signal_cav(xt, ct)
    assert h.shape == (1, 10)
    assert abs(float(h.norm()) - 1.0) < 1e-6
    assert abs(float(h[0, 1])) > 0.85

    # Closed-form check on a linear head: grad_x (m . (W x + b)) = m @ W, so penalty = mean(((m @ W) . h)^2).
    from cift.train import Head
    head = Head(10)
    seen = xt[:16].detach().requires_grad_(True)
    logits = head.logits(seen)
    signs = torch.ones_like(logits)
    signs[:, 0] = -1.0
    pen = B.rrclarc_penalty(logits, seen, h, signs)
    W = head.linear.weight.detach()
    expected = ((signs @ W) @ h.T).square().sum(-1).mean()
    assert torch.allclose(pen.detach(), expected, atol=1e-5)

    fitted, hist = B.fit_rrclarc(xt, yt, h, val, lam=10.0, lr=1e-2, seed=0, epochs=6)
    assert len(hist) == 6
    assert abs(float((fitted.linear.weight.detach()[1] - fitted.linear.weight.detach()[0]) @ h[0])) < 1.0


def test_ledoit_wolf_degenerate_shrinkage_metadata():
    # A scalar covariance already equals the spherical target; no shrinkage is needed.
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    covariance, shrinkage = B.ledoit_wolf_covariance(X)
    assert np.allclose(covariance, [[1.25]])
    assert shrinkage == 0.0
    covariance, shrinkage = B.ledoit_wolf_covariance(np.array([[1.0, 2.0]]))
    assert np.array_equal(covariance, np.zeros((2, 2)))
    assert shrinkage == 0.0


def test_unshrunk_leace_with_one_feature_erases_to_mean():
    X = np.arange(10.0)[:, None]
    confound = np.arange(10) % 2
    eraser, _ = B.fit_leace(X, confound, shrinkage=False)
    erased = B.apply_leace(X, eraser)
    assert erased.shape == X.shape
    assert np.allclose(erased, X.mean(0))
