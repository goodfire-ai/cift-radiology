import numpy as np
import pytest
import torch

from cift import attribution as A
from cift import directions as D
from cift.metrics import evaluate, rank_auc
from cift.train import Head, erase_penalty, gradinput_share


def toy(n=2000, d=16, agree=0.9, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.integers(0, 2, n)
    C = np.where(rng.random(n) < agree, T, 1 - T)
    X = rng.standard_normal((n, d))
    X[:, 0] += 1.0 * (2 * T - 1)
    X[:, 1] += 2.0 * (2 * C - 1)
    return X, T, C


def test_every_direction_is_orthonormal_and_the_dom_finds_the_confound():
    X, T, C = toy()
    rows = D.balanced_construction(T, C)
    dirs = D.fit_directions(X[rows], T[rows], C[rows])
    assert set(D.LINES + D.SPANS) <= set(dirs.variants)
    for name, V in dirs.variants.items():
        assert np.allclose(V @ V.T, np.eye(len(V)), atol=1e-8), name
    # In standardized space the confound sits on feature 1, the task on feature 0.
    assert abs(dirs.variants['plain'][0][1]) > 0.95
    t = D.unit(D.stratified_dom(dirs.scaler(X[rows]), T[rows], C[rows])[0])
    for name in ('pl_000', 'dsvd4_000', 'psvd4_000', 'pls4_000'):
        assert np.allclose(dirs.variants[name] @ t, 0, atol=1e-8), name
    D.qualify(dirs, *toy(seed=1))
    assert dirs.qualification['plain'] > 0.9 and set(dirs.qualified()) == set(dirs.variants)


def test_a_direction_that_misses_the_confound_does_not_qualify():
    X, T, C = toy()
    dirs = D.fit_directions(X, T, C)
    dirs.bases['plain'] = np.eye(X.shape[1])[5]        # a nuisance feature
    D.qualify(dirs, X, T, C)
    assert dirs.qualification['plain'] < 0.6
    assert 'plain' not in dirs.qualified() and 'pl_000' not in dirs.qualified()


def test_balanced_construction_has_equal_cells_and_one_row_per_group():
    X, T, C = toy()
    groups = np.arange(len(T)) // 2
    rows = D.balanced_construction(T, C, groups, cap_per_cell=40)
    assert len(rows) == 160
    assert {int(((T[rows] == t) & (C[rows] == c)).sum()) for t in (0, 1) for c in (0, 1)} == {40}
    assert len(np.unique(groups[rows])) == len(rows)


def test_balanced_auroc_gives_a_pure_confound_reader_nothing():
    X, T, C = toy(n=20000)
    m = evaluate(T, X[:, 1], C)
    assert m['natural_auroc'] > 0.8
    assert abs(m['balanced_auroc'] - 0.5) < 0.02
    assert rank_auc(np.array([0, 1, 0, 1]), np.array([0., 1., 1., 1.])) == pytest.approx(0.75)


def test_penalties_match_their_closed_forms_on_a_linear_head():
    torch.manual_seed(0)
    head, x = Head(8), torch.randn(32, 8)
    V = torch.linalg.qr(torch.randn(8, 2))[0].T
    w, _ = head.margin_weights()
    # Removing span(V) changes the margin by w . P_V x.
    assert torch.allclose(erase_penalty(head, x, V), ((x @ V.T @ V) @ w).square().mean(), atol=1e-5)
    # With a constant gradient w, the share is (w.V)(x.V) / |w * x|^(beta) for beta=0.5 plus a small floor.
    share = gradinput_share(head, x, V)
    total = (w * x).pow(2).sum(-1, keepdim=True)
    expected = (w @ V.T) * (x @ V.T) / (total + 1e-3 * total.mean()).pow(0.25)
    assert torch.allclose(share, expected, atol=1e-5)


def test_centred_gradcam_of_a_mean_pooled_linear_readout():
    torch.manual_seed(0)
    tiles, w = torch.randn(3, 10, 6), torch.randn(6)
    scores = A.tile_scores(tiles, [(w, torch.zeros(()))])
    expected = torch.relu((tiles - tiles.mean(1, keepdim=True)) @ w / 10)
    assert torch.allclose(scores, expected, atol=1e-6)


def test_token_tap_maps_patches_of_a_toy_vit():
    torch.manual_seed(0)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.mix = torch.nn.Linear(4, 4)

        def forward(self, x):
            return x + self.mix(x)

    block = Block()
    tokens = torch.randn(2, 1 + 9, 4)                  # CLS + a 3x3 grid
    with A.TokenTap(block) as tap:
        h = block(tokens)
    feature = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
    maps = A.maps(feature, tap.leaf, [(torch.randn(8), torch.zeros(()))] * 2, prefix=1, grid=3)
    assert maps['gradcam'].shape == (2, 3, 3) and (maps['gradcam'] >= 0).all()
    assert maps['forgrad'].shape == (2, 3, 3)


def test_road_imputation_fills_a_smooth_image_smoothly_and_ranks_patches():
    pytest.importorskip('scipy')
    yy, xx = np.mgrid[0:12, 0:12] / 11.0
    image = (0.3 * yy + 0.5 * xx).astype(np.float32)
    mask = np.zeros_like(image, bool); mask[4:8, 4:8] = True
    filled = A.impute(image, mask, noise=0.0)
    assert np.abs(filled - image).max() < 1e-5          # a linear ramp is its own neighbour mean
    cam = np.zeros((3, 3)); cam[1, 1] = 1.0
    masks = A.removal_masks(cam, patch=4, fractions=(1 / 9,))
    assert masks[('morf', 1 / 9)].sum() == 16 and masks[('morf', 1 / 9)][4:8, 4:8].all()
    out = A.road(np.stack([image] * 3, -1), cam, lambda ims: ims[:, 4:8, 4:8].mean((1, 2, 3)), patch=4, fractions=(1 / 9,))
    assert set(out) == {'original', 'morf', 'random'}


@pytest.mark.slow
def test_cift_beats_erm_when_the_confound_breaks(tmp_path):
    from cift import Config, run_cift
    Xtr, Ttr, Ctr = toy(3000, agree=0.9, seed=1)
    Xva, Tva, Cva = toy(1000, agree=0.9, seed=2)
    Xte, Tte, Cte = toy(4000, agree=0.5, seed=3)
    cfg = Config(lrs=(1e-2,), epochs=8, tuning_seeds=(0,), refit_seeds=(1,),
                 lambdas={'erase': (1.0, 3.0), 'gradinput': (0.1,)}, erase_variants=('plain', 'pl_000', 'dsvd4'),
                 gradinput_variants=('plain',))
    result = run_cift(Xtr, Ttr, Ctr, Xva, Tva, Cva, config=cfg, device='cpu', verbose=False)
    erm, cift = (result.evaluate(Xte, Tte, Cte, w)['balanced_auroc'] for w in ('erm', 'cift'))
    assert cift > erm + 0.03
    # Raw-feature readouts reproduce the heads' margins, and a saved result predicts the same.
    import torch as _t
    w_b = result.raw_readouts('cift')
    raw = np.mean([(_t.as_tensor(Xte, dtype=_t.float32) @ w + b).numpy() for w, b in w_b], 0)
    assert np.allclose(raw, result.predict(Xte), atol=1e-4)
    from cift import CIFTResult
    result.save(tmp_path / 'r.pt')
    assert np.array_equal(CIFTResult.load(tmp_path / 'r.pt').predict(Xte), result.predict(Xte))
