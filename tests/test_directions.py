import numpy as np
import pytest
import torch

from cift import directions as D


def test_fit_directions_stores_task_direction_and_shared_scaler():
    rng = np.random.default_rng(0)
    n, d = 1500, 12
    T = rng.integers(0, 2, n)
    C = np.where(rng.random(n) < 0.85, T, 1 - T)
    X = rng.standard_normal((n, d))
    X[:, 0] += 1.2 * (2 * T - 1)
    X[:, 1] += 2.0 * (2 * C - 1)
    rows = D.balanced_construction(T, C)
    scaler = D.Standardizer.fit(X[rows])
    dirs = D.fit_directions(X[rows], T[rows], C[rows], scaler=scaler)
    assert dirs.scaler is scaler
    assert dirs.task_direction is not None
    assert abs(dirs.task_direction[0]) > 0.90


def test_balanced_construction_multi_and_joint_span():
    rng = np.random.default_rng(7)
    n = 6000
    T = rng.integers(0, 2, n)
    C1 = np.where(rng.random(n) < 0.8, T, 1 - T)
    C2 = np.where(rng.random(n) < 0.8, T, 1 - T)
    C = np.column_stack([C1, C2])
    groups = np.arange(n) // 3
    rows = D.balanced_construction_multi(T, C, groups=groups, cap_per_cell=20)
    assert len(rows) == 8 * 20
    assert len(np.unique(groups[rows])) == len(rows)
    for t in (0, 1):
        for c1 in (0, 1):
            for c2 in (0, 1):
                assert int(((T[rows] == t) & (C1[rows] == c1) & (C2[rows] == c2)).sum()) == 20

    v1 = np.zeros((1, 8)); v1[0, 1] = 1.0
    v2 = np.zeros((1, 8)); v2[0, 1] = 0.6; v2[0, 2] = 0.8
    V = D.joint_span(v1, v2)
    assert V.shape == (2, 8)
    assert np.allclose(V @ V.T, np.eye(2), atol=1e-8)


def test_joint_span_keeps_the_union_when_component_spans_overlap():
    eye = np.eye(4)
    # The shared e2 row is dependent, but e3 must survive even though it comes after that row.
    basis = D.joint_span(eye[:2], eye[1:3], eye[:1])
    assert basis.shape == (3, 4)
    assert np.allclose(basis @ basis.T, np.eye(3))
    assert np.allclose(basis.T @ basis, np.diag([1., 1., 1., 0.]))
    assert np.allclose(D.joint_span(eye, eye).T @ D.joint_span(eye, eye), eye)
    assert D.joint_span(eye[0], eye[0]).shape == (1, 4)
    with pytest.raises(D.InsufficientData, match='nonzero'):
        D.joint_span(np.zeros((1, 4)))


@pytest.mark.parametrize('mean,scale', [([0., 0.], [1., 0.]), ([0., np.nan], [1., 1.]),
                                      ([0.], [1.])])
def test_prefitted_direction_validation_rejects_invalid_standardizer(mean, scale):
    bundle = D.Directions(D.Standardizer(np.asarray(mean), np.asarray(scale)),
                          variants={'plain': np.array([[1., 0.]])})
    with pytest.raises(ValueError, match='standardizer'):
        D.validate_directions(bundle, 2)


def test_counterfactual_dom_svd_averages_per_group_and_recovers_mean_axis():
    torch.manual_seed(0)
    n_reports, n_swaps, d = 60, 4, 24
    true_u = torch.zeros(d); true_u[3] = 1.0
    orig, cf, gids = [], [], []
    for r in range(n_reports):
        base = torch.randn(d)
        for _ in range(n_swaps):
            swap_noise = torch.randn(d) * 0.2
            orig.append(base + 3.0 * true_u)
            cf.append(base + swap_noise)
            gids.append(r)
    span = D.counterfactual_dom_svd(torch.stack(orig), torch.stack(cf), group_ids=torch.tensor(gids), rank=4)
    assert isinstance(span, torch.Tensor) and span.shape == (4, d)
    assert torch.allclose(span @ span.T, torch.eye(4), atol=1e-5)
    assert abs(float(span[0] @ true_u)) > 0.98


def test_prompt_contrast_direction_recovers_shift_and_neutral_mean():
    torch.manual_seed(1)
    d = 16
    true_v = torch.zeros(d); true_v[5] = 1.0
    neutral = torch.randn(500, d) + 2.5 * true_v
    history = neutral + 1.8 * true_v + 0.1 * torch.randn(500, d)
    v, mu_neutral = D.prompt_contrast_direction(history, neutral)
    assert isinstance(v, torch.Tensor) and v.shape == (d,)
    assert abs(float(v.norm()) - 1.0) < 1e-6
    assert float(v @ true_v) > 0.99
    assert abs(mu_neutral - 2.5) < 0.2
