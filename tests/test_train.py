import numpy as np
import torch

from cift.metrics import amplification, confound_dependence, evaluate, evaluate_multi
from cift.train import Head, fit, ridge_penalty


def toy(n=2000, d=16, agree=0.9, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.integers(0, 2, n)
    C = np.where(rng.random(n) < agree, T, 1 - T)
    X = rng.standard_normal((n, d))
    X[:, 0] += 1.0 * (2 * T - 1)
    X[:, 1] += 2.0 * (2 * C - 1)
    return X, T, C


def test_ridge_penalty_and_fit_shrinks_weights():
    torch.manual_seed(0)
    head = Head(8)
    assert torch.allclose(ridge_penalty(head), head.linear.weight.pow(2).sum())

    X, T, _ = toy(n=600, d=12, seed=4)
    x = torch.as_tensor(X[:400], dtype=torch.float32)
    y = torch.as_tensor(T[:400], dtype=torch.int64)
    val = (torch.as_tensor(X[400:], dtype=torch.float32), torch.as_tensor(T[400:], dtype=torch.int64))
    h0, _ = fit(x, y, val, method='erm', lam=0.0, lr=1e-2, seed=0, epochs=10, ridge=0.0)
    h1, _ = fit(x, y, val, method='erm', lam=0.0, lr=1e-2, seed=0, epochs=10, ridge=5.0)
    assert float(h1.linear.weight.detach().norm()) < float(h0.linear.weight.detach().norm())


def test_confound_dependence_accuracy_gap_and_amplification():
    X, T, C = toy(n=20000)
    m = evaluate(T, X[:, 1], C)
    assert m['confound_dependence'] > 0.4
    assert m['consistent_accuracy'] > 0.85
    assert m['accuracy_gap'] > 0.5

    # Pure task predictor has ~0 confound dependence.
    assert abs(confound_dependence(T, X[:, 0], C, sign=1)) < 0.03

    # Pure confound predictor amplifies imbalance relative to ground-truth labels.
    amp = amplification(T, (X[:, 1] > 0).astype(int), C)
    assert amp['amplification'] > 0.1


def test_evaluate_multi_eight_cells():
    rng = np.random.default_rng(11)
    n = 16000
    T = rng.integers(0, 2, n)
    C1 = np.where(rng.random(n) < 0.8, T, 1 - T)
    C2 = np.where(rng.random(n) < 0.8, 1 - T, T)  # negative association
    scores = 2.0 * (2 * C1 - 1) - 2.0 * (2 * C2 - 1) + rng.standard_normal(n) * 0.2
    m = evaluate_multi(T, scores, np.column_stack([C1, C2]), signs=[1, -1])
    assert abs(m['balanced_auroc'] - 0.5) < 0.03
    assert m['all_consistent_accuracy'] > 0.95
    assert m['all_inconsistent_accuracy'] < 0.05
    assert len(m['per_confound']) == 2
