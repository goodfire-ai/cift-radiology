import numpy as np
import pytest

from cift import Config, run_cift, run_cift_multi


def toy_single(n=2000, d=16, agree=0.9, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.integers(0, 2, n)
    C = np.where(rng.random(n) < agree, T, 1 - T)
    X = rng.standard_normal((n, d))
    X[:, 0] += 1.0 * (2 * T - 1)
    X[:, 1] += 2.0 * (2 * C - 1)
    return X.astype(np.float32), T, C


def toy_two(n=3000, d=20, agree=0.85, seed=0):
    rng = np.random.default_rng(seed)
    T = rng.integers(0, 2, n)
    C1 = np.where(rng.random(n) < agree, T, 1 - T)
    C2 = np.where(rng.random(n) < agree, T, 1 - T)
    X = rng.standard_normal((n, d))
    X[:, 0] += 1.0 * (2 * T - 1)
    X[:, 1] += 2.2 * (2 * C1 - 1)
    X[:, 2] += 2.2 * (2 * C2 - 1)
    return X.astype(np.float32), T, np.column_stack([C1, C2])


@pytest.mark.slow
def test_cift_lowers_confound_reading_and_preserves_task_direction_on_reload(tmp_path):
    from cift import CIFTResult
    Xtr, Ttr, Ctr = toy_single(2500, agree=0.9, seed=1)
    Xva, Tva, Cva = toy_single(1000, agree=0.9, seed=2)
    cfg = Config(lrs=(1e-2,), epochs=8, tuning_seeds=(0,), refit_seeds=(1,),
                 lambdas={'erase': (1.0, 3.0), 'gradinput': (0.1,)},
                 erase_variants=('plain', 'pl_000'), gradinput_variants=('plain',))
    result = run_cift(Xtr, Ttr, Ctr, Xva, Tva, Cva, config=cfg, device='cpu', verbose=False)
    readings = result.readings(Xva)
    assert readings['cift']['confound'] < readings['erm']['confound'] - 0.15
    assert readings['cift']['task'] > 0.2
    result.save(tmp_path / 'r.pt')
    loaded = CIFTResult.load(tmp_path / 'r.pt')
    assert loaded.directions.task_direction is not None
    assert np.allclose(loaded.directions.task_direction, result.directions.task_direction)


@pytest.mark.slow
def test_multi_confound_joint_penalty_beats_erm_and_single_penalties():
    Xtr, Ttr, Ctr = toy_two(3000, agree=0.85, seed=1)
    Xva, Tva, Cva = toy_two(1500, agree=0.85, seed=2)
    Xte, Tte, Cte = toy_two(4000, agree=0.50, seed=3)
    cfg = Config(lrs=(1e-2,), epochs=10, tuning_seeds=(0,), refit_seeds=(1,),
                 lambdas={'erase': (1.0, 3.0), 'gradinput': (0.1,)},
                 erase_variants=('plain', 'pl_000'), gradinput_variants=('plain',))
    res = run_cift_multi(Xtr, Ttr, Ctr, Xva, Tva, Cva, names=('A', 'B'), config=cfg, device='cpu', verbose=False)
    m_erm = res.evaluate(Xte, Tte, Cte, 'erm')
    m_a = res.evaluate(Xte, Tte, Cte, 'A')
    m_b = res.evaluate(Xte, Tte, Cte, 'B')
    m_both = res.evaluate(Xte, Tte, Cte, 'both')
    assert m_both['balanced_auroc'] > m_erm['balanced_auroc'] + 0.08
    assert m_both['balanced_auroc'] > max(m_a['balanced_auroc'], m_b['balanced_auroc']) + 0.02
    assert m_both['all_inconsistent_accuracy'] > max(m_a['all_inconsistent_accuracy'], m_b['all_inconsistent_accuracy'])


def test_evaluate_seed_mean_differs_from_ensemble_and_matches_per_seed_average():
    """Counterexample verifying aggregate='seed_mean' averages per-seed metrics rather than scoring mean margins."""
    import torch
    from cift import CIFTResult, Directions
    from cift.directions import Standardizer
    from cift.train import Head

    X = np.array([[2.0, 0.0], [0.0, 2.0], [0.8, 0.8], [-1.0, -1.0]], dtype=np.float32)
    T = np.array([1, 1, 0, 0])
    C = np.array([1, 0, 1, 0])
    h1, h2 = Head(2), Head(2)
    with torch.no_grad():
        for h in (h1, h2):
            h.linear.weight.zero_(); h.linear.bias.zero_()
        # h1 margins: [2.0, 0.0, 0.8, -1.0] -> AUROC = 3/4 = 0.75
        h1.linear.weight[1, 0] = 1.0
        # h2 margins: [0.0, 2.0, 0.8, -1.0] -> AUROC = 3/4 = 0.75
        h2.linear.weight[1, 1] = 1.0
        # Seed-mean margins: [1.0, 1.0, 0.8, -1.0] -> ensemble AUROC = 1.0!
    dirs = Directions(Standardizer(np.zeros(2), np.ones(2)))
    res = CIFTResult(dirs, Config(), 1, [], {}, {}, {}, {'erm': [h1, h2], 'cift': [h1, h2]})
    m_seed = res.evaluate(X, T, C, 'cift', aggregate='seed_mean')
    m_ens = res.evaluate(X, T, C, 'cift', aggregate='ensemble')
    assert m_seed['natural_auroc'] == pytest.approx(0.75, abs=1e-6)
    assert m_ens['natural_auroc'] == pytest.approx(1.0, abs=1e-6)
    assert len(m_seed['per_seed']) == 2


def test_run_cift_supports_separate_larger_construction_pool_and_prefitted_directions():
    from cift import balanced_construction, fit_directions
    Xpool, Tpool, Cpool = toy_single(2400, agree=0.85, seed=10)
    Xtr, Ttr, Ctr = toy_single(400, agree=0.9, seed=11)        # smaller than construction pool
    Xva, Tva, Cva = toy_single(600, agree=0.9, seed=12)
    cfg = Config(lrs=(1e-2,), epochs=5, tuning_seeds=(0,), refit_seeds=(1,),
                 lambdas={'erase': (1.0,), 'gradinput': (0.1,)},
                 erase_variants=('plain',), gradinput_variants=('plain',))
    res1 = run_cift(Xtr, Ttr, Ctr, Xva, Tva, Cva, config=cfg, device='cpu', verbose=False,
                    construction=(Xpool, Tpool, Cpool))
    rows = balanced_construction(Tpool, Cpool, seed=cfg.construction_seed)
    assert len(rows) > len(Xtr)
    dirs = fit_directions(Xpool[rows], Tpool[rows], Cpool[rows])
    res2 = run_cift(Xtr, Ttr, Ctr, Xva, Tva, Cva, config=cfg, device='cpu', verbose=False,
                    directions=dirs)
    assert np.allclose(res1.predict(Xva), res2.predict(Xva), atol=1e-5)


def test_qualification_override_keeps_every_requested_family():
    from cift.directions import Directions, Standardizer
    Xtr, Ttr, Ctr = toy_single(160, d=4, agree=0.5, seed=50)
    Xva, Tva, Cva = toy_single(160, d=4, agree=0.5, seed=51)
    bundle = Directions(Standardizer(np.zeros(4), np.ones(4)),
                        variants={'plain': np.eye(4)[1:2], 'ray': np.eye(4)[2:3]},
                        families={'plain': ['plain'], 'ray': ['ray']},
                        qualification={'plain': 0.8, 'ray': 0.6})
    cfg = Config(lrs=(1e-2,), epochs=3, tuning_seeds=(0,), refit_seeds=(1,),
                 lambdas={'erase': (1.,), 'gradinput': ()}, erase_variants=('plain', 'ray'),
                 gradinput_variants=(), require_qualified=False)
    result = run_cift(Xtr, Ttr, Ctr, Xva, Tva, Cva, directions=bundle, config=cfg,
                      device='cpu', verbose=False)
    assert {row['variant'] for row in result.rows} == {'none', 'plain', 'ray'}


def _balanced_two(seed, per_cell=20, d=4):
    labels = np.repeat(np.array([[t, a, b] for t in (0, 1) for a in (0, 1) for b in (0, 1)]),
                       per_cell, axis=0)
    X = np.random.default_rng(seed).standard_normal((len(labels), d))
    X[:, :3] += 2 * (2 * labels - 1)
    return X, labels[:, 0], labels[:, 1:]


@pytest.mark.parametrize('multi', [False, True])
def test_prefitted_partial_qualification_preserves_supplied_scores_and_fills_missing(multi):
    from cift import directions as D
    train, val = _balanced_two(61), _balanced_two(62)
    scaler = D.Standardizer(np.zeros(4), np.ones(4))
    bundles = {}
    for j in range(2):
        base = np.eye(4)[j + 1]
        bundles[f'C{j}'] = D.Directions(
            scaler, variants={'plain': base[None], 'ray': base[None]},
            families={'plain': ['plain'], 'ray': ['ray']}, bases={'plain': base, 'ray': base},
            qualification={'plain': 0.61})
    cfg = Config(lrs=(1e-2,), epochs=3, tuning_seeds=(0,), refit_seeds=(1,),
                 lambdas={'erase': (1.,), 'gradinput': ()}, erase_variants=('plain', 'ray'),
                 gradinput_variants=())
    if multi:
        result = run_cift_multi(*train, *val, directions=bundles, config=cfg, include_singles=False,
                                device='cpu', verbose=False)
        checked = list(bundles.values())
    else:
        result = run_cift(train[0], train[1], train[2][:, 0], val[0], val[1], val[2][:, 0],
                          directions=bundles['C0'], config=cfg, device='cpu', verbose=False)
        checked = [bundles['C0']]
    assert {row['variant'] for row in result.rows} == {'none', 'ray'}
    for bundle in checked:
        assert bundle.qualification['plain'] == 0.61
        assert bundle.qualification['ray'] > 0.70
    # An explicit full requalification still replaces cached scores by default.
    D.qualify(bundles['C0'], val[0], val[1], val[2][:, 0])
    assert bundles['C0'].qualification['plain'] == bundles['C0'].qualification['ray']


@pytest.mark.parametrize('variant,component_rank', [('plain', 1), ('dsvd4', 4)])
def test_multi_handles_overlapping_spans_and_only_builds_requested_variants(monkeypatch, variant, component_rank):
    from cift import directions as D
    train, val = _balanced_two(104), _balanced_two(105)
    ranks = []
    original = D.joint_span

    def record_span(*bases):
        ranks.extend(len(basis) for basis in bases)
        return original(*bases)

    monkeypatch.setattr(D, 'joint_span', record_span)
    cfg = Config(lrs=(1e-2,), epochs=3, tuning_seeds=(0,), refit_seeds=(1,),
                 lambdas={'erase': (1.,), 'gradinput': ()}, erase_variants=(variant,),
                 gradinput_variants=(), require_qualified=False)
    result = run_cift_multi(*train, *val, config=cfg, include_singles=False, device='cpu', verbose=False)
    assert ranks == [component_rank, component_rank]
    assert set(result.heads) == {'erm', 'both'}
    assert np.isfinite(result.predict(val[0])).all()


def test_multi_prefitted_directions_match_a_separate_construction_pool():
    from cift import directions as D
    pool, train, val = _balanced_two(21, per_cell=40), _balanced_two(22), _balanced_two(23)
    cfg = Config(lrs=(1e-2,), epochs=3, tuning_seeds=(0,), refit_seeds=(1,),
                 lambdas={'erase': (1.,), 'gradinput': ()}, erase_variants=('plain',),
                 gradinput_variants=(), require_qualified=False, construction_cap_per_cell=25)
    names = ('tube', 'view')
    from_pool = run_cift_multi(*train, *val, names=names, config=cfg, construction=pool,
                               device='cpu', verbose=False)
    rows = D.balanced_construction_multi(pool[1], pool[2], cap_per_cell=25, seed=cfg.construction_seed)
    scaler = D.Standardizer.fit(pool[0][rows])
    bundles = {name: D.fit_directions(pool[0][rows], pool[1][rows], pool[2][rows, j], scaler=scaler)
               for j, name in enumerate(names)}
    prefitted = run_cift_multi(*train, *val, names=names, config=cfg, directions=bundles,
                               device='cpu', verbose=False)
    for name in ('erm', *names, 'both'):
        assert np.allclose(from_pool.predict(val[0], name), prefitted.predict(val[0], name), atol=1e-6)


@pytest.mark.parametrize('problem', ['keys', 'scale', 'width', 'duplicate_names', 'reserved_name'])
def test_multi_prefitted_directions_reject_incompatible_spaces_and_names(problem):
    from copy import deepcopy
    from cift import directions as D
    train, val = _balanced_two(31), _balanced_two(32)
    scaler = D.Standardizer.fit(train[0])
    bundles = {f'C{j}': D.fit_directions(train[0], train[1], train[2][:, j], scaler=scaler)
               for j in range(2)}
    bundles = deepcopy(bundles)
    names = ('C0', 'C1')
    if problem == 'keys':
        bundles['unexpected'] = bundles.pop('C1')
    elif problem == 'scale':
        bundles['C1'].scaler = D.Standardizer(scaler.mean.copy(), scaler.scale * 2)
    elif problem == 'width':
        bundles['C1'].variants['plain'] = np.array([[1., 0., 0.]])
    elif problem == 'duplicate_names':
        names = ('C0', 'C0')
    else:
        names = ('C0', 'both')
    with pytest.raises(ValueError):
        run_cift_multi(*train, *val, names=names, directions=bundles, device='cpu', verbose=False)
