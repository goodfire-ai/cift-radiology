"""CIFT end to end: fit DoM directions, sweep penalized heads along every one, keep the best on validation.

Single confound:
    result = run_cift(X_train, task_train, confound_train, X_val, task_val, confound_val)
    margins = result.predict(X_test)            # seed-mean margin of the selected CIFT head
    result.evaluate(X_test, task_test, confound_test)  # mean per-seed test metrics (paper protocol)

Separate direction-construction pool (as in MIMIC-CXR, where construction can exceed the 8,192
head-training cap, or in Fig. 3A's fixed-direction sample-scaling ladder):
    result = run_cift(X_train, task_train, confound_train, X_val, task_val, confound_val,
                      construction=(X_pool, task_pool, confound_pool, patient_pool))

Multiple confounds jointly:
    result = run_cift_multi(X_train, task_train, confounds_train, X_val, task_val, confounds_val)
    result.evaluate(X_test, task_test, confounds_test, which='both')

Protocol (matching MIMIC-CXR in the paper):
  1. Directions are fit on a construction sample balanced over the task x confound cells, drawn from
     `construction` if provided else from the training rows (one row per patient when `groups` is
     given). Features are standardized with that sample's mean and scale.
  2. Each direction family is qualified on validation: its base direction must read the confound
     within each task stratum at mean AUROC > 0.70, or its variants are left out.
  3. Every configuration trains at the tuning seeds: ERM at each learning rate; erasure along all ten
     DoM directions and gradient-input along the four rank-1 lines, at each lambda and learning rate.
     Each head keeps the epoch with the best natural validation AUROC.
  4. Per (method, direction), lambda and learning rate are chosen by the mean over tuning seeds of
     balanced validation AUROC, then natural AUROC, then accuracy. The best penalty is the
     (method, direction) that ranks first by the same key, so no test data enters any choice.
  5. ERM and the best penalty are refit at fresh seeds. `evaluate()` computes metrics per refit seed
     and averages them (`aggregate='seed_mean'`, matching Methods), or scores the ensembled seed-mean
     margin when `aggregate='ensemble'`.
"""
from __future__ import annotations

import itertools
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from . import directions as D
from .diagnostics import head_reading
from .metrics import association_sign, evaluate, evaluate_multi
from .train import Head, fit, readout

ERASE_LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
GRADINPUT_LAMBDAS = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)


@dataclass
class Config:
    lrs: tuple = (1e-3, 1e-5)
    epochs: int = 200
    batch: int = 64
    lambdas: dict = field(default_factory=lambda: {'erase': ERASE_LAMBDAS, 'gradinput': GRADINPUT_LAMBDAS})
    erase_variants: tuple = D.LINES + D.SPANS
    gradinput_variants: tuple = D.LINES
    tuning_seeds: tuple = (0, 1, 2)
    refit_seeds: tuple = (3, 4, 5)
    construction_cap_per_cell: int | None = None
    construction_seed: int = 0
    require_qualified: bool = True
    ridge: float = 0.0


def _key(row):
    return (row['val_balanced_auroc'], row['val_natural_auroc'], row['val_accuracy'])


def _mean_metrics(per_seed):
    """Average scalar and per-cell metrics across a non-empty list of per-seed evaluation dicts."""
    if len(per_seed) == 1:
        return dict(per_seed[0], per_seed=per_seed)
    out = {}
    for k, v in per_seed[0].items():
        if k == 'cell_counts':
            out[k] = dict(v)
        elif k == 'cell_accuracy':
            out[k] = {
                ck: None if any(s[k][ck] is None for s in per_seed)
                else float(np.mean([s[k][ck] for s in per_seed]))
                for ck in v
            }
        elif k == 'per_confound':
            out[k] = [_mean_metrics([s[k][j] for s in per_seed]) for j in range(len(v))]
        elif v is None or any(s[k] is None for s in per_seed):
            out[k] = None
        else:
            out[k] = float(np.mean([s[k] for s in per_seed]))
    out['per_seed'] = per_seed
    return out


def _unpack_construction(construction, fallback_X, fallback_T, fallback_C, fallback_groups):
    if construction is None:
        return fallback_X, fallback_T, fallback_C, fallback_groups
    if len(construction) == 3:
        return construction[0], construction[1], construction[2], None
    if len(construction) == 4:
        return construction
    raise ValueError('construction must be (X, task, confound) or (X, task, confound, groups)')


@dataclass
class CIFTResult:
    directions: D.Directions
    config: Config
    sign: int
    rows: list                       # one per configuration: seed means of the validation metrics
    chosen: dict                     # per (method, variant): the selected row
    erm: dict                        # selected ERM row
    best: dict                       # selected best-penalty row
    heads: dict                      # {'erm': [Head], 'cift': [Head]} at the refit seeds

    def standardize(self, X):
        return torch.as_tensor(self.directions.scaler(X), dtype=torch.float32)

    def predict_seeds(self, X, which='cift'):
        """Per-seed margins on raw features X (n, d): list of 1-d numpy arrays, one per refit seed."""
        z = self.standardize(X)
        return [readout(h.cpu(), z) for h in self.heads[which]]

    def predict(self, X, which='cift'):
        """Seed-mean margin on raw features X (n, d). Positive means the task label is predicted."""
        return np.mean(self.predict_seeds(X, which), 0)

    def evaluate(self, X, task, confound, which='cift', aggregate='seed_mean', threshold=0.0):
        """Evaluate refit heads on (X, task, confound).

        Parameters
        ----------
        aggregate : {'seed_mean', 'ensemble'}
            `'seed_mean'` (default, matching Methods) computes every metric per refit seed and
            averages across seeds (with individual seed dicts under `'per_seed'`). `'ensemble'`
            averages margins across seeds first and evaluates the ensembled prediction once.
        """
        if aggregate == 'ensemble':
            return evaluate(task, self.predict(X, which), confound, self.sign, threshold=threshold)
        if aggregate == 'seed_mean':
            per_seed = [evaluate(task, m, confound, self.sign, threshold=threshold)
                        for m in self.predict_seeds(X, which)]
            return _mean_metrics(per_seed)
        raise ValueError("aggregate must be 'seed_mean' or 'ensemble'")

    def readings(self, X_validation, variant='plain'):
        """Normalized head weights along the confound and target-finding directions for ERM and CIFT."""
        z = self.directions.scaler(X_validation)
        u = self.directions.variants[variant][0]
        t = self.directions.task_direction
        out = {}
        for which in ('erm', 'cift'):
            out[which] = dict(
                confound=head_reading(self.heads[which], z, u, sign=self.sign),
                task=None if t is None else head_reading(self.heads[which], z, t, sign=1),
            )
        return out

    def raw_readouts(self, which='cift', X_validation=None):
        """Each refit head as (w, b) on *raw* features: margin = x @ w + b. With validation features,
        scaled so validation margins have unit spread, which makes maps of different heads comparable."""
        mean = torch.as_tensor(self.directions.scaler.mean, dtype=torch.float32)
        scale = torch.as_tensor(self.directions.scaler.scale, dtype=torch.float32)
        out = []
        for head in self.heads[which]:
            w, b = (t.cpu().float() for t in head.margin_weights())
            w, b = w / scale, b - (mean / scale) @ w
            if X_validation is not None:
                sd = (torch.as_tensor(X_validation, dtype=torch.float32) @ w + b).std()
                w, b = w / sd, b / sd
            out.append((w, b))
        return out

    def summary(self):
        lines = [f"ERM: lr {self.erm['lr']:g}, val balanced AUROC {self.erm['val_balanced_auroc']:.3f}, "
                 f"natural {self.erm['val_natural_auroc']:.3f}",
                 f"CIFT: {self.best['method']} along {self.best['variant']}, lambda {self.best['lam']:g}, lr {self.best['lr']:g}, "
                 f"val balanced AUROC {self.best['val_balanced_auroc']:.3f}, natural {self.best['val_natural_auroc']:.3f}",
                 'Qualification (within-task confound AUROC of each family, > 0.70 to enter): '
                 + ', '.join(f'{k} {v:.3f}' if v is not None else f'{k} n/a' for k, v in self.directions.qualification.items())]
        return '\n'.join(lines)

    def save(self, path):
        torch.save({'scaler': asdict(self.directions.scaler), 'variants': self.directions.variants,
                    'families': self.directions.families, 'qualification': self.directions.qualification,
                    'task_direction': self.directions.task_direction,
                    'config': asdict(self.config), 'sign': self.sign, 'rows': self.rows, 'erm': self.erm, 'best': self.best,
                    'chosen': [dict(v, method=k[0], variant=k[1]) for k, v in self.chosen.items()],
                    'heads': {k: [h.state_dict() for h in hs] for k, hs in self.heads.items()}}, path)

    @classmethod
    def load(cls, path):
        s = torch.load(path, weights_only=False, map_location='cpu')
        d = D.Directions(D.Standardizer(**s['scaler']), s['variants'], s['families'],
                         qualification=s['qualification'], task_direction=s.get('task_direction'))
        heads = {}
        for k, states in s['heads'].items():
            heads[k] = []
            for state in states:
                h = Head(state['linear.weight'].shape[1]); h.load_state_dict(state); heads[k].append(h.eval())
        chosen = {(r['method'], r['variant']): r for r in s['chosen']}
        cfg_fields = set(Config.__dataclass_fields__)
        cfg = Config(**{k: v for k, v in s['config'].items() if k in cfg_fields})
        return cls(d, cfg, s['sign'], s['rows'], chosen, s['erm'], s['best'], heads)


def run_cift(X_train, task_train, confound_train, X_val, task_val, confound_val, groups=None,
             config=None, device=None, verbose=True, construction=None, directions=None):
    """Fit directions, sweep, select and refit. Features are raw (n, d) arrays, labels binary.

    `groups` (patient or group ids aligned with the training rows) keeps one row per group in the
    construction sample. Pass `construction=(X_c, task_c, confound_c[, groups_c])` to draw the
    balanced direction-construction sample from a separate pool (e.g. when construction exceeds the
    8,192-patient head-training cap), or pass pre-fitted `directions` directly (e.g. for sample-size
    scaling with a fixed direction). Validation should be split by patient too, and test kept out.
    """
    cfg = config or Config()
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    T, C = np.asarray(task_train).astype(np.int64), np.asarray(confound_train).astype(np.int64)
    TV, CV = np.asarray(task_val).astype(np.int64), np.asarray(confound_val).astype(np.int64)
    X_train, X_val = np.asarray(X_train), np.asarray(X_val)
    if (X_train.ndim != 2 or X_val.ndim != 2 or X_train.shape[1] != X_val.shape[1] or
            T.shape != (len(X_train),) or C.shape != T.shape or
            TV.shape != (len(X_val),) or CV.shape != TV.shape):
        raise ValueError('training and validation features must have matching widths and aligned labels')
    log = print if verbose else (lambda *a, **k: None)

    if directions is not None:
        dirs = D.validate_directions(directions, X_train.shape[1])
        D.qualify(dirs, X_val, TV, CV, overwrite=False)
    else:
        Xc, Tc, Cc, Gc = _unpack_construction(construction, X_train, T, C, groups)
        Tc, Cc = np.asarray(Tc).astype(np.int64), np.asarray(Cc).astype(np.int64)
        rows = D.balanced_construction(Tc, Cc, Gc, cfg.construction_cap_per_cell, cfg.construction_seed)
        dirs = D.fit_directions(np.asarray(Xc)[rows], Tc[rows], Cc[rows])
        D.qualify(dirs, X_val, TV, CV)
        log(f'construction: {len(rows)} rows ({len(rows) // 4} per cell); qualification: '
            + ', '.join(f'{k} {v:.3f}' if v is not None else f'{k} n/a' for k, v in dirs.qualification.items()))
    usable = set(dirs.qualified()) if cfg.require_qualified else set(dirs.variants)
    if dirs.dropped:
        log('dropped:', dirs.dropped)
    if not usable:
        if cfg.require_qualified:
            raise D.InsufficientData('no direction reads the confound within task strata above 0.70 on validation; '
                                     'the confound is not linearly located in these features (set require_qualified=False to force)')
        usable = set(dirs.variants)

    to = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype, device=device)
    x, y = to(dirs.scaler(X_train)), to(T, torch.int64)
    vx, vy = to(dirs.scaler(X_val)), to(TV, torch.int64)
    sign = association_sign(T, C)

    grid = [('erm', 'none', 0.0, lr) for lr in cfg.lrs]
    for method, variants in (('erase', cfg.erase_variants), ('gradinput', cfg.gradinput_variants)):
        for variant, lam, lr in itertools.product(variants, cfg.lambdas[method], cfg.lrs):
            if variant in usable:
                grid.append((method, variant, float(lam), lr))
    if not any(method != 'erm' for method, _, _, _ in grid):
        raise D.InsufficientData('no requested penalized configuration has a usable direction')
    log(f'sweep: {len(grid)} configurations x {len(cfg.tuning_seeds)} seeds on {device}')

    def train(method, variant, lam, lr, seed):
        V = None if method == 'erm' else dirs.variants[variant]
        head, _ = fit(x, y, (vx, vy), V, method, lam, lr, seed, cfg.epochs, cfg.batch, ridge=cfg.ridge)
        return head

    table, start = [], time.time()
    for i, (method, variant, lam, lr) in enumerate(grid):
        scores = [evaluate(TV, readout(train(method, variant, lam, lr, s), vx), CV, sign) for s in cfg.tuning_seeds]
        mean = lambda m: float(np.mean([s[m] for s in scores]))
        table.append(dict(method=method, variant=variant, lam=lam, lr=lr, val_balanced_auroc=mean('balanced_auroc'),
                          val_natural_auroc=mean('natural_auroc'), val_accuracy=mean('accuracy'),
                          val_worst_group_accuracy=mean('worst_group_accuracy')))
        log(f'  [{i + 1}/{len(grid)}] {method:9s} {variant:10s} lam {lam:<7g} lr {lr:<7g} '
            f'balanced {table[-1]["val_balanced_auroc"]:.3f} natural {table[-1]["val_natural_auroc"]:.3f} '
            f'({time.time() - start:.0f}s)')

    chosen = {}
    for row in table:
        k = (row['method'], row['variant'])
        if k not in chosen or _key(row) > _key(chosen[k]):
            chosen[k] = row
    erm = chosen[('erm', 'none')]
    best = max((r for k, r in chosen.items() if k[0] != 'erm'), key=_key)
    log(f'selected: ERM lr {erm["lr"]:g}; CIFT {best["method"]} along {best["variant"]} lambda {best["lam"]:g} lr {best["lr"]:g}')

    heads = {'erm': [train('erm', 'none', 0.0, erm['lr'], s).cpu() for s in cfg.refit_seeds],
             'cift': [train(best['method'], best['variant'], best['lam'], best['lr'], s).cpu() for s in cfg.refit_seeds]}
    return CIFTResult(dirs, cfg, sign, table, chosen, erm, best, heads)


@dataclass
class MultiCIFTResult:
    """Result of joint multi-confound CIFT (`run_cift_multi`)."""
    scaler: D.Standardizer
    directions: dict[str, D.Directions]
    names: tuple[str, ...]
    signs: dict[str, int]
    config: Config
    rows: list
    best: dict[str, dict]            # target ('erm', each confound name, 'both') -> selected row
    heads: dict[str, list[Head]]     # target -> refit heads

    def standardize(self, X):
        return torch.as_tensor(self.scaler(X), dtype=torch.float32)

    def predict_seeds(self, X, which='both'):
        z = self.standardize(X)
        return [readout(h.cpu(), z) for h in self.heads[which]]

    def predict(self, X, which='both'):
        return np.mean(self.predict_seeds(X, which), 0)

    def evaluate(self, X, task, confounds, which='both', aggregate='seed_mean', threshold=0.0):
        """Evaluate refit heads (`aggregate='seed_mean'` matches Methods; `'ensemble'` scores mean margins)."""
        signs = [self.signs[n] for n in self.names]
        if aggregate == 'ensemble':
            return evaluate_multi(task, self.predict(X, which), confounds, signs, threshold=threshold)
        if aggregate == 'seed_mean':
            per_seed = [evaluate_multi(task, m, confounds, signs, threshold=threshold)
                        for m in self.predict_seeds(X, which)]
            return _mean_metrics(per_seed)
        raise ValueError("aggregate must be 'seed_mean' or 'ensemble'")

    def summary(self):
        lines = []
        for target in ('erm',) + self.names + ('both',):
            if target not in self.best:
                continue
            r = self.best[target]
            if target == 'erm':
                lines.append(f"ERM: lr {r['lr']:g}, val 2^(1+m)-cell balanced AUROC {r['val_balanced_auroc']:.3f}, "
                             f"natural {r['val_natural_auroc']:.3f}")
            else:
                lines.append(f"CIFT ({target}): {r['method']} along {r['variant']}, lambda {r['lam']:g}, lr {r['lr']:g}, "
                             f"val balanced AUROC {r['val_balanced_auroc']:.3f}, natural {r['val_natural_auroc']:.3f}")
        return '\n'.join(lines)


def run_cift_multi(X_train, task_train, confounds_train, X_val, task_val, confounds_val,
                   names=None, groups=None, config=None, include_singles=True, device=None, verbose=True,
                   construction=None, directions=None):
    """Joint multi-confound CIFT: balance over 2^(1+m) cells, fit directions per confound, and penalize
    their joint orthonormal span (optionally also fitting each single-confound arm for comparison).

    `confounds_train` and `confounds_val` are (n, m) binary arrays. Pass `construction=(X_c, task_c,
    confounds_c[, groups_c])` to draw the 2^(1+m)-cell balanced construction sample from a separate pool.
    Alternatively, `directions` is a mapping from each confound name to a pre-fitted `Directions`
    bundle. Its keys must match `names` (default C0, C1, ...); all bundles must use identical
    standardizer means/scales and match the input feature width. Pre-fitted directions take
    precedence over `construction`; missing qualification scores are measured on this validation set.
    Selection uses mean tuning-seed 2^(1+m)-cell balanced validation AUROC.
    """
    cfg = config or Config()
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    T = np.asarray(task_train).astype(np.int64)
    TV = np.asarray(task_val).astype(np.int64)
    C = np.asarray(confounds_train).astype(np.int64)
    CV = np.asarray(confounds_val).astype(np.int64)
    if (C.ndim != 2 or CV.ndim != 2 or C.shape[1] != CV.shape[1] or C.shape[1] < 2 or
            C.shape[0] != len(T) or CV.shape[0] != len(TV)):
        raise ValueError('confounds_train and confounds_val must be (n, m) arrays with m >= 2')
    X_train, X_val = np.asarray(X_train), np.asarray(X_val)
    if (X_train.ndim != 2 or X_val.ndim != 2 or X_train.shape[1] != X_val.shape[1] or
            len(X_train) != len(T) or len(X_val) != len(TV)):
        raise ValueError('training and validation features must have matching widths and aligned labels')
    m = C.shape[1]
    names = tuple(names) if names is not None else tuple(f'C{j}' for j in range(m))
    if len(names) != m:
        raise ValueError('names must match the number of confounds')
    if (any(not isinstance(name, str) or not name or name in ('erm', 'both') for name in names) or
            len(set(names)) != m):
        raise ValueError("confound names must be unique nonempty strings other than 'erm' and 'both'")
    log = print if verbose else (lambda *a, **k: None)

    if directions is not None:
        if not isinstance(directions, Mapping) or set(directions) != set(names):
            raise ValueError('directions must be a mapping with exactly the confound names as keys')
        first = D.validate_directions(directions[names[0]], X_train.shape[1])
        scaler = first.scaler
        for name in names[1:]:
            D.validate_directions(directions[name], X_train.shape[1], scaler=scaler)
    else:
        Xc, Tc, Cc, Gc = _unpack_construction(construction, X_train, T, C, groups)
        Tc, Cc = np.asarray(Tc).astype(np.int64), np.asarray(Cc).astype(np.int64)
        if Cc.ndim != 2 or Cc.shape != (len(Tc), m):
            raise ValueError('construction confounds must align with task rows and the same confound columns')
        c_rows = D.balanced_construction_multi(Tc, Cc, groups=Gc, cap_per_cell=cfg.construction_cap_per_cell,
                                               seed=cfg.construction_seed)
        X_c = np.asarray(Xc, dtype=np.float64)[c_rows]
        if X_c.shape[1] != X_train.shape[1]:
            raise ValueError('construction features must match the head-training feature width')
        scaler = D.Standardizer.fit(X_c)
    bundles, usable_per = {}, {}
    for j, name in enumerate(names):
        b = (directions[name] if directions is not None else
             D.fit_directions(X_c, Tc[c_rows], Cc[c_rows, j], scaler=scaler))
        D.qualify(b, X_val, TV, CV[:, j], overwrite=directions is None)
        u = set(b.qualified()) if cfg.require_qualified else set(b.variants)
        if not u:
            if cfg.require_qualified:
                raise D.InsufficientData(f'no direction qualified for confound {name!r}')
            u = set(b.variants)
        bundles[name] = b
        usable_per[name] = u

    signs = {name: association_sign(T, C[:, j]) for j, name in enumerate(names)}
    sign_list = [signs[n] for n in names]
    targets = {name: [name] for name in names} if include_singles else {}
    targets['both'] = list(names)

    spans = {}
    requested = set(cfg.erase_variants) | set(cfg.gradinput_variants)
    for target, cols in targets.items():
        shared = requested.intersection(*(usable_per[c] for c in cols))
        for variant in sorted(shared):
            spans[(target, variant)] = D.joint_span(*(bundles[c].variants[variant] for c in cols))
        if not shared:
            raise D.InsufficientData(f'no requested direction is usable for target {target!r}')

    to = lambda a, dtype=torch.float32: torch.as_tensor(a, dtype=dtype, device=device)
    x, y = to(scaler(X_train)), to(T, torch.int64)
    vx, vy = to(scaler(X_val)), to(TV, torch.int64)

    grid = [('erm', 'erm', 'none', 0.0, lr) for lr in cfg.lrs]
    for target in targets:
        for method, variants in (('erase', cfg.erase_variants), ('gradinput', cfg.gradinput_variants)):
            for variant, lam, lr in itertools.product(variants, cfg.lambdas[method], cfg.lrs):
                if (target, variant) in spans:
                    grid.append((target, method, variant, float(lam), lr))
        if not any(row[0] == target for row in grid):
            raise D.InsufficientData(f'no requested penalized configuration is available for target {target!r}')
    log(f'multi-confound sweep ({names}): {len(grid)} configs x {len(cfg.tuning_seeds)} seeds on {device}')

    def train(target, method, variant, lam, lr, seed):
        V = None if method == 'erm' else spans[(target, variant)]
        head, _ = fit(x, y, (vx, vy), V, method, lam, lr, seed, cfg.epochs, cfg.batch, ridge=cfg.ridge)
        return head

    table = []
    for target, method, variant, lam, lr in grid:
        scores = [evaluate_multi(TV, readout(train(target, method, variant, lam, lr, s), vx), CV, sign_list)
                  for s in cfg.tuning_seeds]
        mean = lambda k: float(np.mean([s[k] for s in scores]))
        table.append(dict(target=target, method=method, variant=variant, lam=lam, lr=lr,
                          val_balanced_auroc=mean('balanced_auroc'), val_natural_auroc=mean('natural_auroc'),
                          val_accuracy=mean('accuracy'), val_worst_group_accuracy=mean('worst_group_accuracy')))

    best = {}
    for row in table:
        t = row['target']
        if t not in best or _key(row) > _key(best[t]):
            best[t] = row

    heads = {t: [train(t, r['method'], r['variant'], r['lam'], r['lr'], s).cpu() for s in cfg.refit_seeds]
             for t, r in best.items()}
    return MultiCIFTResult(scaler, bundles, names, signs, cfg, table, best, heads)
