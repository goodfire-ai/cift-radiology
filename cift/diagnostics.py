"""Pre-training reliance diagnostics, head readings, and the exploratory gain predictor / keep rule.

Before training any penalized head, three validation diagnostics measured on an unpenalized head
anticipate whether CIFT will substantially improve balanced discrimination (Fig. 2B-C of the paper):

    G  erasable gap: how much the unpenalized head's accuracy gap (consistent - inconsistent) drops
       when the confound direction (orthogonalized denoised DoM) is projected out at inference.
    H  headroom: mean over seeds of balanced validation AUROC of a head trained on the largest
       confound-balanced sample minus that of the head trained on the natural sample.
    D  confound dependence: within each task class, full-validation AUROC of the seed-mean margin of
       fresh reference ERM heads for confound-present versus confound-absent examples, averaged over
       classes, minus 0.5. These heads are selected independently of the split-validation G/H heads.

`head_reading` measures a head's normalized weight along any unit direction u, <w, u> / sd(g(x_val)),
used to verify that CIFT lowers confound weight and preserves or raises target-finding weight.

Note on predictor evaluation: `GainPredictor.leave_one_group_out` implements the paper's exploratory
leave-one-confound-out protocol across a multi-pair benchmark; `GainPredictor.from_mimic` holds the
all-222 MIMIC-CXR regression coefficients for scoring a single new task out of sample.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch

from . import directions as D
from .metrics import amplification, association_sign, confound_dependence, evaluate
from .train import fit, project_out, readout

# Least-squares coefficients fitted across all 222 MIMIC-CXR pairs for the reference arm's
# validation balanced-AUROC gain (Supplementary Section S1.5).
MIMIC_GAIN_COEFFICIENTS = dict(intercept=-0.0041, G=0.0739, H=0.1421, D=0.0537)
KEEP_THRESHOLD = 0.01


def _as_heads(heads):
    return heads if isinstance(heads, (list, tuple)) else [heads]


def head_reading(heads, x_val, direction, sign=1):
    """Normalized weight along unit `direction`: sign * <w, u> / sd(g(x_val)), averaged over seeds.

    Both `x_val` and `direction` must live in the head's standardized feature space.
    """
    hs = _as_heads(heads)
    u = torch.as_tensor(np.asarray(direction, dtype=np.float32).reshape(-1), dtype=torch.float32)
    u = u / u.norm().clamp(min=1e-12)
    x = torch.as_tensor(x_val, dtype=torch.float32)
    s = 1.0 if sign >= 0 else -1.0
    readings = []
    for head in hs:
        dev = next(head.parameters()).device
        w, _ = head.margin_weights()
        margins = readout(head, x.to(dev))
        sd = float(np.std(margins))
        if sd <= 1e-12:
            readings.append(0.0)
        else:
            readings.append(s * float(w.detach().cpu().float() @ u) / sd)
    return float(np.mean(readings))


def erasable_gap(heads, x_val, task_val, confound_val, direction, sign=1):
    """Erasable gap G: drop in accuracy gap when `direction` is projected out of `x_val` without retraining.

    Averaged across seed heads. Positive values mean the unpenalized head's shortcut gap sits along
    `direction` and can be removed directly from its readout.
    """
    hs = _as_heads(heads)
    V = torch.as_tensor(np.asarray(direction, dtype=np.float32), dtype=torch.float32)
    V = V[None] if V.ndim == 1 else V
    x = torch.as_tensor(x_val, dtype=torch.float32)
    x_erased = project_out(x, V)
    drops = []
    for head in hs:
        dev = next(head.parameters()).device
        m_intact = evaluate(task_val, readout(head, x.to(dev)), confound_val, sign)
        m_erased = evaluate(task_val, readout(head, x_erased.to(dev)), confound_val, sign)
        if m_intact['accuracy_gap'] is None or m_erased['accuracy_gap'] is None:
            return None
        drops.append(m_intact['accuracy_gap'] - m_erased['accuracy_gap'])
    return float(np.mean(drops))


def headroom(erm_balanced_auroc, balanced_erm_balanced_auroc):
    """Headroom H: balanced validation AUROC of balanced-sample ERM minus natural-sample ERM."""
    if erm_balanced_auroc is None or balanced_erm_balanced_auroc is None:
        return None
    return float(balanced_erm_balanced_auroc - erm_balanced_auroc)


@dataclass
class GainPredictor:
    """Linear gain predictor over (G, H, D) and keep rule (predicted validation gain > threshold)."""
    intercept: float
    coef_G: float
    coef_H: float
    coef_D: float

    @classmethod
    def from_mimic(cls):
        """Return the paper's all-222 MIMIC-CXR regression coefficients for single-task out-of-sample use."""
        c = MIMIC_GAIN_COEFFICIENTS
        return cls(c['intercept'], c['G'], c['H'], c['D'])

    @classmethod
    def fit(cls, G, H, D_vals, gains):
        """Ordinary least-squares fit of `gains` on (1, G, H, D)."""
        X = np.column_stack([np.ones(len(gains)), np.asarray(G, float), np.asarray(H, float), np.asarray(D_vals, float)])
        beta, *_ = np.linalg.lstsq(X, np.asarray(gains, float), rcond=None)
        return cls(float(beta[0]), float(beta[1]), float(beta[2]), float(beta[3]))

    def predict(self, G, H, D_vals):
        """Predicted balanced-AUROC gain for scalar or array inputs."""
        G, H, D_vals = np.asarray(G, float), np.asarray(H, float), np.asarray(D_vals, float)
        out = self.intercept + self.coef_G * G + self.coef_H * H + self.coef_D * D_vals
        return float(out) if out.ndim == 0 else out

    def keep(self, G, H, D_vals, threshold=KEEP_THRESHOLD):
        """Whether each pair clears the keep-rule bar (default > 0.01 balanced AUROC)."""
        pred = self.predict(G, H, D_vals)
        return bool(pred > threshold) if np.ndim(pred) == 0 else (pred > threshold)

    @classmethod
    def leave_one_group_out(cls, G, H, D_vals, gains, groups):
        """Held-out predictions where each group (e.g. confound name) is excluded from its own fit."""
        G, H, D_vals = np.asarray(G, float), np.asarray(H, float), np.asarray(D_vals, float)
        gains, groups = np.asarray(gains, float), np.asarray(groups)
        preds = np.empty(len(gains), dtype=np.float64)
        for g in np.unique(groups):
            mask = groups == g
            model = cls.fit(G[~mask], H[~mask], D_vals[~mask], gains[~mask])
            preds[mask] = model.predict(G[mask], H[mask], D_vals[mask])
        return preds


def _validation_halves(n, val_groups=None, seed=0):
    """Original patient hash split, or a seeded row split when patient IDs are unavailable."""
    if val_groups is not None:
        if len(val_groups) != n:
            raise ValueError('val_groups must align with validation rows')
        choose = np.array([int(hashlib.sha256(f'screen-half|{g}'.encode()).hexdigest(), 16) % 2 == 0
                           for g in val_groups], dtype=bool)
        return choose, ~choose
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    choose = np.zeros(n, dtype=bool)
    choose[idx[:n // 2]] = True
    return choose, ~choose


def measure_diagnostics(X_train, task_train, confound_train, X_val, task_val, confound_val,
                        groups=None, val_groups=None, lrs=(1e-3, 1e-5), seeds=(0, 1, 2),
                        epochs=200, batch=64, direction_variant='ry_000', device=None,
                        construction=None, predictor=None, directions=None, refit_seeds=(3, 4, 5),
                        balanced_training=None):
    """Measure pre-training diagnostics (G, H, D), readings, and amplification before any penalized fit.

    G/H: split validation into checkpoint/lr selection and measurement halves, using the original
    patient hash when `val_groups` is given (otherwise a deterministic row split). Natural ERM and
    balanced-sample ERM tune learning rate by mean natural AUROC on the selection half at `seeds`;
    G and H average per-seed metrics on the measurement half.

    D: independently tune natural-sample ERM on *all* validation rows, ranking learning rates by
    mean balanced AUROC, then natural AUROC, then accuracy, with input order breaking remaining ties.
    Refit at disjoint `refit_seeds` (default 3, 4, 5) and compute D on their seed-mean margin over all
    validation rows, matching the original reference-head protocol. Every head's checkpoint maximizes
    natural validation AUROC, then accuracy. `D_per_seed` reports the mean of per-seed D values as a
    separate statistic; `dependence_erm_lr` records D's learning rate, while `erm_lr` belongs to G/H.

    Pass `construction=(X_c, task_c, confound_c[, groups_c])` for a separate construction pool, or
    `directions=<Directions>` to reuse pre-fitted directions and their standardizer. With pre-fitted
    directions, `construction` still supplies the pool for the H reference head (otherwise training
    rows supply it); it does not refit directions or the scaler. H uses a separate deterministic
    balanced draw (seed 1; direction construction uses seed 0). This is generic array sampling:
    pass `balanced_training=(X_b, task_b, confound_b)` to use an already selected balanced sample
    verbatim, as required to reproduce dataset-specific patient sampling. Its four cells must be
    equally sized and nonempty. Supply the same natural head-training rows and construction
    standardizer as the reference run, plus the original balanced sample for exact H reproduction.

    By default `predicted_gain` uses
    `GainPredictor.from_mimic()` (the all-222 MIMIC-CXR fit) for single-task out-of-sample use; across
    a multi-pair benchmark, fit leave-one-confound-out predictions with `GainPredictor.leave_one_group_out`.
    """
    lrs, seeds, refit_seeds = tuple(lrs), tuple(seeds), tuple(refit_seeds)
    if not lrs or not seeds or not refit_seeds:
        raise ValueError('lrs, seeds and refit_seeds must be nonempty')
    if set(seeds) & set(refit_seeds):
        raise ValueError('refit_seeds must be disjoint from tuning seeds')
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    X_train, X_val = np.asarray(X_train), np.asarray(X_val)
    if X_train.ndim != 2 or X_val.ndim != 2 or X_train.shape[1] != X_val.shape[1]:
        raise ValueError('training and validation features must be matrices with the same width')
    T, C = np.asarray(task_train).astype(np.int64), np.asarray(confound_train).astype(np.int64)
    TV, CV = np.asarray(task_val).astype(np.int64), np.asarray(confound_val).astype(np.int64)
    sign = association_sign(T, C)

    if construction is None:
        Xc, Tc, Cc, Gc = X_train, T, C, groups
    elif len(construction) == 3:
        Xc, Tc, Cc, Gc = construction[0], construction[1], construction[2], None
    elif len(construction) == 4:
        Xc, Tc, Cc, Gc = construction
    else:
        raise ValueError('construction must be (X, task, confound) or (X, task, confound, groups)')
    Tc, Cc = np.asarray(Tc).astype(np.int64), np.asarray(Cc).astype(np.int64)

    if directions is None:
        c_rows = D.balanced_construction(Tc, Cc, groups=Gc, seed=0)
        dirs = D.fit_directions(np.asarray(Xc)[c_rows], Tc[c_rows], Cc[c_rows])
        D.qualify(dirs, X_val, TV, CV)
    else:
        dirs = D.validate_directions(directions, X_train.shape[1])
        D.qualify(dirs, X_val, TV, CV, overwrite=False)
    if 'plain' not in dirs.variants:
        raise ValueError('directions must include plain for the confound reading')

    if balanced_training is None:
        b_rows = D.balanced_construction(Tc, Cc, groups=Gc, seed=1)
        Xb, Tb = np.asarray(Xc)[b_rows], Tc[b_rows]
    else:
        if len(balanced_training) != 3:
            raise ValueError('balanced_training must be (X, task, confound)')
        Xb, Tb, Cb = (np.asarray(a) for a in balanced_training)
        if (Xb.ndim != 2 or Xb.shape[1] != X_train.shape[1] or not np.isfinite(Xb).all() or
                Tb.shape != (len(Xb),) or Cb.shape != (len(Xb),) or
                not np.isin(Tb, (0, 1)).all() or not np.isin(Cb, (0, 1)).all()):
            raise ValueError('balanced_training must have finite features of the same width and aligned binary labels')
        Tb, Cb = Tb.astype(np.int64), Cb.astype(np.int64)
        cells = np.bincount(2 * Tb + Cb, minlength=4)
        if not cells[0] or not np.all(cells == cells[0]):
            raise ValueError('balanced_training must have four equal nonempty task/confound cells')

    variant = direction_variant if direction_variant in dirs.variants else (
        'pl_000' if 'pl_000' in dirs.variants else 'plain')
    v_ref = dirs.variants[variant]

    choose, measure = _validation_halves(len(TV), val_groups=val_groups, seed=0)
    if not choose.any() or not measure.any():
        raise D.InsufficientData('validation must have nonempty selection and measurement halves')
    to = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype, device=device)
    Z_tr = dirs.scaler(X_train)
    Z_bal = dirs.scaler(Xb)
    Z_val = dirs.scaler(X_val)
    x_tr, y_tr = to(Z_tr), to(T, torch.int64)
    x_bal, y_bal = to(Z_bal), to(Tb, torch.int64)
    x_ch, y_ch = to(Z_val[choose]), to(TV[choose], torch.int64)
    x_ms = to(Z_val[measure])
    x_val, y_val = to(Z_val), to(TV, torch.int64)

    def _fit_arm(x, y, vx, vy, task_v, confound_v, balanced=False):
        by_lr = {}
        for lr in lrs:
            heads = [fit(x, y, (vx, vy), lr=lr, seed=s, epochs=epochs, batch=batch)[0] for s in seeds]
            metrics = [evaluate(task_v, readout(h, vx), confound_v, sign) for h in heads]
            fields = ('balanced_auroc', 'natural_auroc', 'accuracy') if balanced else ('natural_auroc',)
            if any(m[k] is None for m in metrics for k in fields):
                raise D.InsufficientData('validation selection metrics are undefined; check task/confound cells')
            score = tuple(float(np.mean([m[k] for m in metrics])) for k in fields)
            by_lr[lr] = (score, heads)
        best_lr = max(lrs, key=lambda lr: by_lr[lr][0])
        return best_lr, by_lr[best_lr][1]

    erm_lr, erm_heads = _fit_arm(x_tr, y_tr, x_ch, y_ch, TV[choose], CV[choose])
    bal_lr, bal_heads = _fit_arm(x_bal, y_bal, x_ch, y_ch, TV[choose], CV[choose])
    dependence_lr, _ = _fit_arm(x_tr, y_tr, x_val, y_val, TV, CV, balanced=True)
    dependence_heads = [fit(x_tr, y_tr, (x_val, y_val), lr=dependence_lr, seed=s,
                            epochs=epochs, batch=batch)[0] for s in refit_seeds]
    dependence_margins = [np.asarray(readout(h, x_val), dtype=np.float64) for h in dependence_heads]

    erm_seed_margins = [readout(h, x_ms) for h in erm_heads]
    bal_seed_margins = [readout(h, x_ms) for h in bal_heads]
    erm_seed_bal = [evaluate(TV[measure], m, CV[measure], sign)['balanced_auroc'] for m in erm_seed_margins]
    bal_seed_bal = [evaluate(TV[measure], m, CV[measure], sign)['balanced_auroc'] for m in bal_seed_margins]
    erm_bal_mean = None if None in erm_seed_bal else float(np.mean(erm_seed_bal))
    bal_bal_mean = None if None in bal_seed_bal else float(np.mean(bal_seed_bal))

    erm_mean_margin = np.mean(erm_seed_margins, axis=0)
    G = erasable_gap(erm_heads, Z_val[measure], TV[measure], CV[measure], v_ref, sign)
    H = headroom(erm_bal_mean, bal_bal_mean)
    D_val = confound_dependence(TV, np.mean(dependence_margins, axis=0), CV, sign)
    d_seeds = [confound_dependence(TV, m, CV, sign) for m in dependence_margins]
    D_per_seed = None if None in d_seeds else float(np.mean(d_seeds))

    pred_model = GainPredictor.from_mimic() if predictor is None else predictor
    pred = None if None in (G, H, D_val) else pred_model.predict(G, H, D_val)

    r_conf = head_reading(erm_heads, Z_val[measure], np.atleast_2d(dirs.variants['plain'])[0], sign=sign)
    r_task = (head_reading(erm_heads, Z_val[measure], dirs.task_direction, sign=1)
              if dirs.task_direction is not None else None)
    amp = amplification(TV[measure], (erm_mean_margin > 0).astype(np.int64), CV[measure])

    return dict(G=G, H=H, D=D_val, D_per_seed=D_per_seed, predicted_gain=pred,
                keep=None if pred is None else bool(pred > KEEP_THRESHOLD),
                direction_variant=variant, sign=sign, erm_lr=erm_lr, balanced_erm_lr=bal_lr,
                dependence_erm_lr=dependence_lr, dependence_refit_seeds=refit_seeds,
                n_training=dict(natural=len(T), balanced=len(Tb)),
                n_validation=dict(choose=int(choose.sum()), measure=int(measure.sum()), dependence=len(TV)),
                reading_confound=r_conf, reading_task=r_task, amplification=amp,
                qualification=dict(dirs.qualification))
