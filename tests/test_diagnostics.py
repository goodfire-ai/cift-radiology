import numpy as np
import pytest
import torch

from cift import diagnostics as diag
from cift.train import Head


def test_head_reading_matches_definition():
    torch.manual_seed(0)
    head = Head(6)
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.zero_()
        head.linear.weight[1, 1] = 2.0
        head.linear.weight[0, 1] = 0.0
    x = torch.randn(5000, 6)
    u = np.zeros(6); u[1] = 1.0
    # Margin is 2 * x[:, 1], so sd(g) ~= 2 and <w, u> / sd(g) ~= 1.
    r_pos = diag.head_reading(head, x, u, sign=1)
    r_neg = diag.head_reading(head, x, u, sign=-1)
    assert abs(r_pos - 1.0) < 0.05
    assert r_neg == pytest.approx(-r_pos, abs=1e-6)


def test_erasable_gap_positive_for_confound_reader():
    rng = np.random.default_rng(0)
    n, d = 4000, 8
    T = rng.integers(0, 2, n)
    C = np.where(rng.random(n) < 0.85, T, 1 - T)
    X = rng.standard_normal((n, d)).astype(np.float32)
    X[:, 0] += 0.8 * (2 * T - 1)
    X[:, 1] += 2.5 * (2 * C - 1)

    head = Head(d)
    with torch.no_grad():
        head.linear.weight.zero_()
        head.linear.bias.zero_()
        head.linear.weight[1, 0] = 0.5
        head.linear.weight[1, 1] = 2.0
    u = np.zeros(d); u[1] = 1.0
    G = diag.erasable_gap(head, X, T, C, u, sign=1)
    assert G > 0.4


def test_gain_predictor_mimic_fit_and_logo():
    mimic = diag.GainPredictor.from_mimic()
    assert mimic.predict(0.0, 0.0, 0.0) == pytest.approx(-0.0041)
    assert mimic.keep(0.3, 0.1, 0.2) is True
    assert mimic.keep(0.0, 0.0, 0.0) is False

    rng = np.random.default_rng(3)
    m = 60
    G = rng.uniform(0, 0.5, m)
    H = rng.uniform(0, 0.2, m)
    D = rng.uniform(0, 0.4, m)
    y = -0.005 + 0.08 * G + 0.15 * H + 0.06 * D
    fitted = diag.GainPredictor.fit(G, H, D, y)
    assert fitted.intercept == pytest.approx(-0.005, abs=1e-6)
    assert fitted.coef_G == pytest.approx(0.08, abs=1e-6)
    assert fitted.coef_H == pytest.approx(0.15, abs=1e-6)
    assert fitted.coef_D == pytest.approx(0.06, abs=1e-6)

    groups = np.repeat(np.arange(10), 6)
    preds = diag.GainPredictor.leave_one_group_out(G, H, D, y, groups)
    assert np.allclose(preds, y, atol=1e-6)


def test_measure_diagnostics_flags_strong_confound():
    rng = np.random.default_rng(5)

    def make(n, agree):
        T = rng.integers(0, 2, n)
        C = np.where(rng.random(n) < agree, T, 1 - T)
        X = rng.standard_normal((n, 16)).astype(np.float32)
        X[:, 0] += 0.7 * (2 * T - 1)
        X[:, 1] += 2.8 * (2 * C - 1)
        return X, T, C

    Xtr, Ttr, Ctr = make(2000, 0.9)
    Xva, Tva, Cva = make(1200, 0.9)
    out = diag.measure_diagnostics(Xtr, Ttr, Ctr, Xva, Tva, Cva, lrs=(1e-2,), seeds=(0,), epochs=10, device='cpu')
    assert out['G'] > 0.2
    assert out['D'] > 0.15
    assert out['reading_confound'] > 0.3
    assert out['keep'] is True


def test_patient_halves_match_original_screen_split():
    # Fixed assignments from the original patient hash, including repeated patient rows.
    patients = np.repeat(np.arange(12), 2)
    choose, measure = diag._validation_halves(len(patients), patients)
    assert np.array_equal(choose, np.isin(patients, [0, 1, 2, 3, 5, 6]))
    assert np.array_equal(measure, ~choose)


def _diagnostic_data(seed, counts=(60, 20, 20, 60)):
    rng = np.random.default_rng(seed)
    labels = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], counts, axis=0)
    task, confound = labels.T
    x = rng.standard_normal((len(task), 8))
    x[:, 0] += 0.7 * (2 * task - 1)
    x[:, 1] += 1.2 * (2 * confound - 1)
    return x, task, confound


def test_prefitted_diagnostics_match_separate_construction_pool(monkeypatch):
    from cift import directions as D

    train, val = _diagnostic_data(21), _diagnostic_data(22)
    construction = _diagnostic_data(23, counts=(70, 70, 70, 70))
    kw = dict(construction=construction, lrs=(0.01,), seeds=(0,), refit_seeds=(3,),
              epochs=4, batch=64, device='cpu')
    expected = diag.measure_diagnostics(*train, *val, **kw)
    rows = D.balanced_construction(construction[1], construction[2], seed=0)
    dirs = D.fit_directions(*(a[rows] for a in construction))
    D.qualify(dirs, *val)
    scaler_before = (dirs.scaler.mean.copy(), dirs.scaler.scale.copy())

    def unexpected_fit(*args, **kwargs):
        raise AssertionError('pre-fitted directions must not be refitted')

    monkeypatch.setattr(D, 'fit_directions', unexpected_fit)
    actual = diag.measure_diagnostics(*train, *val, directions=dirs, **kw)
    assert actual == expected
    assert np.array_equal(dirs.scaler.mean, scaler_before[0])
    assert np.array_equal(dirs.scaler.scale, scaler_before[1])
    with pytest.raises(ValueError, match='feature width'):
        diag.measure_diagnostics(train[0][:, :-1], train[1], train[2],
                                 val[0][:, :-1], val[1], val[2], directions=dirs, **kw)


def test_dependence_matches_fresh_reference_erm_on_all_validation_rows():
    from cift import Config, run_cift
    from cift import directions as D
    from cift.metrics import rank_auc

    train, val = _diagnostic_data(31), _diagnostic_data(32)
    rows = D.balanced_construction(train[1], train[2], seed=0)
    dirs = D.fit_directions(*(a[rows] for a in train))
    cfg = Config(lrs=(0.02, 0.002), tuning_seeds=(0, 1, 2), refit_seeds=(3, 4, 5),
                 epochs=4, batch=64, erase_variants=('plain',), gradinput_variants=(),
                 lambdas={'erase': (1.0,), 'gradinput': ()}, require_qualified=False)
    result = run_cift(*train, *val, directions=dirs, config=cfg, device='cpu', verbose=False)
    margins = np.asarray(result.predict_seeds(val[0], which='erm'), dtype=np.float64)
    mean_margin = margins.mean(0)
    expected = np.mean([rank_auc(val[2][val[1] == t], mean_margin[val[1] == t]) for t in (0, 1)]) - 0.5
    expected_per_seed = np.mean([
        np.mean([rank_auc(val[2][val[1] == t], m[val[1] == t]) for t in (0, 1)]) - 0.5
        for m in margins
    ])

    out = diag.measure_diagnostics(*train, *val, directions=dirs, lrs=cfg.lrs,
                                   seeds=cfg.tuning_seeds, epochs=cfg.epochs, device='cpu')
    assert out['dependence_erm_lr'] == result.erm['lr']
    assert out['dependence_refit_seeds'] == (3, 4, 5)
    assert out['n_validation']['dependence'] == len(val[0])
    assert out['D'] == pytest.approx(expected, abs=1e-12)
    assert out['D_per_seed'] == pytest.approx(expected_per_seed, abs=1e-12)


def test_dependence_selection_is_independent_of_split_diagnostic_heads(monkeypatch):
    from cift import directions as D
    from cift.metrics import confound_dependence

    rng = np.random.default_rng(14)
    labels = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], [45, 5, 5, 45], axis=0)
    task, confound = labels.T
    x = np.zeros((len(task), 4), dtype=np.float32)
    x[:, 0] = 0.6 * (2 * task - 1) + rng.standard_normal(len(task))
    x[:, 1] = 2 * confound - 1
    dirs = D.Directions(D.Standardizer(np.zeros(4), np.ones(4)),
                        {'plain': np.eye(4)[[1]], 'ry_000': np.eye(4)[[1]]},
                        {'plain': ['plain', 'ry_000']}, task_direction=np.eye(4)[0])
    calls, fresh_heads = [], []

    def controlled_fit(train_x, train_y, validation, lr, seed, **kwargs):
        calls.append((len(validation[0]), lr, seed))
        head = Head(4)
        with torch.no_grad():
            head.linear.weight.zero_()
            head.linear.bias.zero_()
            # The confound wins natural AUROC; the task feature wins balanced AUROC.
            head.linear.weight[1, 1 if lr == 0.1 else 0] = 1
            if seed in (3, 4, 5):
                head.linear.weight[1, 1] = {3: -2.0, 4: 0.0, 5: 2.0}[seed]
                fresh_heads.append(head)
        return head, []

    monkeypatch.setattr(diag, 'fit', controlled_fit)
    out = diag.measure_diagnostics(x, task, confound, x, task, confound, directions=dirs,
                                   lrs=(0.1, 0.01), device='cpu')
    assert out['erm_lr'] == 0.1
    assert out['dependence_erm_lr'] == 0.01
    assert calls[-3:] == [(len(x), 0.01, s) for s in (3, 4, 5)]
    assert [(n, lr, s) for n, lr, s in calls if n == len(x) and s < 3] == [
        (len(x), lr, s) for lr in (0.1, 0.01) for s in (0, 1, 2)
    ]
    scores = np.asarray([diag.readout(h, torch.tensor(x)) for h in fresh_heads], dtype=np.float64)
    expected = confound_dependence(task, scores.mean(0), confound)
    per_seed = np.mean([confound_dependence(task, s, confound) for s in scores])
    assert out['D'] == pytest.approx(expected)
    assert out['D_per_seed'] == pytest.approx(per_seed)
    assert abs(expected - per_seed) > 0.01
    _, measured = diag._validation_halves(len(x))
    assert abs(expected - confound_dependence(task[measured], scores.mean(0)[measured], confound[measured])) > 0.001


def test_diagnostics_reject_reused_refit_seeds():
    data = _diagnostic_data(7)
    with pytest.raises(ValueError, match='disjoint'):
        diag.measure_diagnostics(*data, *data, seeds=(0, 1, 2), refit_seeds=(2, 3, 4))


def test_balanced_reference_is_independent_and_explicit_sample_is_used(monkeypatch):
    from cift import directions as D

    train, val = _diagnostic_data(51), _diagnostic_data(52)
    sampling, original_sample = [], D.balanced_construction

    def record_sample(*args, **kwargs):
        rows = original_sample(*args, **kwargs)
        sampling.append((kwargs.get('seed', 0), rows.copy()))
        return rows

    monkeypatch.setattr(D, 'balanced_construction', record_sample)
    kw = dict(lrs=(0.01,), seeds=(0,), refit_seeds=(3,), epochs=4, device='cpu')
    expected = diag.measure_diagnostics(*train, *val, **kw)
    assert [s for s, _ in sampling] == [0, 1]
    assert not np.array_equal(sampling[0][1], sampling[1][1])
    dirs = D.fit_directions(*(a[sampling[0][1]] for a in train))
    balanced = _diagnostic_data(53, counts=(11, 11, 11, 11))
    calls, original_fit = [], diag.fit

    def record_fit(x, y, *args, **kwargs):
        calls.append((x.cpu().numpy().copy(), y.cpu().numpy().copy()))
        return original_fit(x, y, *args, **kwargs)

    def unexpected_sample(*args, **kwargs):
        raise AssertionError('explicit directions and balanced sample must bypass sampling')

    monkeypatch.setattr(diag, 'fit', record_fit)
    monkeypatch.setattr(D, 'balanced_construction', unexpected_sample)
    actual = diag.measure_diagnostics(*train, *val, directions=dirs, balanced_training=balanced, **kw)
    assert actual['D'] == expected['D']
    assert actual['D_per_seed'] == expected['D_per_seed']
    assert actual['G'] == expected['G']
    assert actual['n_training']['balanced'] == len(balanced[0])
    balanced_calls = [(x, y) for x, y in calls if len(x) == len(balanced[0])]
    assert len(balanced_calls) == 1
    assert np.allclose(balanced_calls[0][0], dirs.scaler(balanced[0]))
    assert np.array_equal(balanced_calls[0][1], balanced[1])
    with pytest.raises(ValueError, match='four equal nonempty'):
        diag.measure_diagnostics(*train, *val, directions=dirs,
                                 balanced_training=tuple(a[:-1] for a in balanced), **kw)
