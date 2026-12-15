"""Where a confound sits in internal representations: difference-of-means (DoM) directions and spans.

Every estimator here locates the displacement along which internal activations shift when a concept
changes, rather than a separating hyperplane's normal. Discriminants (linear probes, LDA) divide by
the within-class covariance and therefore prefer a quiet axis that detects the confound over the loud
axis that carries it; as penalty directions they leave readout reliance unrepaired.

For frozen image encoders, `fit_directions` returns ten candidate directions in one standardized space:

    plain       stratified DoM: mean confound shift within each task stratum, averaged (rank 1)
    ray         denoised DoM: Fisher's discriminant inside the rank-4 DoM-SVD span (rank 1)
    dsvd4       DoM SVD: mean shift plus top 3 residual principal directions of pseudo-pair diffs (rank 4)
    psvd4       paired SVD: top 4 singular directions of uncentred pseudo-pair differences (rank 4)
    pls4        partial least squares against the confound label (rank 4)
    <name>_000  each of the above rotated orthogonal to the target-finding direction (`pl_000`, `ry_000`, ...):
                `pl_000` and the rank-4 spans project out the plain task DoM `t`, whereas `ry_000` projects
                out the denoised task DoM `tr` (matching the MIMIC-CXR pipeline)

For generative vision-language models, `counterfactual_dom_svd` estimates a rank-k DoM-SVD span from
paired counterfactual activations (such as swapping a chest-tube phrase for other devices while holding
the image fixed, as in MAIRA-2), and `prompt_contrast_direction` estimates a unit prompt-shift vector
and neutral-prompt baseline coordinate (as in CheXOne's history direction v_hist).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import torch

QUALIFY_THRESHOLD = 0.70
SPAN_RANK = 4
RAY_RANK = 4
LINES = ('plain', 'pl_000', 'ray', 'ry_000')
SPANS = ('dsvd4', 'dsvd4_000', 'psvd4', 'psvd4_000', 'pls4', 'pls4_000')


class InsufficientData(ValueError):
    """A direction is undefined on the rows given (an empty cell, too few rows for the rank)."""


@dataclass
class Standardizer:
    """Per-feature z-scoring fit on the construction rows. Directions live in this space."""
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, X, floor=1e-8):
        X = np.asarray(X, dtype=np.float64)
        return cls(X.mean(0), np.maximum(X.std(0), floor))

    def __call__(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.scale


@dataclass
class Directions:
    """Candidate directions, each an orthonormal (k, d) row basis in `scaler` coordinates.

    `qualification[family]` is the validation within-task confound AUROC of the family's base
    direction (filled by `qualify`); `families` maps each family to the variants it owns.
    `task_direction` is the unit target-finding DoM direction in standardized coordinates.
    """
    scaler: Standardizer
    variants: dict[str, np.ndarray] = field(default_factory=dict)
    families: dict[str, list[str]] = field(default_factory=dict)
    bases: dict[str, np.ndarray] = field(default_factory=dict)
    dropped: dict[str, str] = field(default_factory=dict)
    qualification: dict[str, float | None] = field(default_factory=dict)
    task_direction: np.ndarray | None = None

    def qualified(self, threshold=QUALIFY_THRESHOLD):
        """Variants whose family's base direction reads the confound above `threshold` on validation."""
        keep = [f for f, auc in self.qualification.items() if auc is not None and auc > threshold]
        return [v for f in keep for v in self.families[f] if v in self.variants]


def validate_directions(directions, n_features, scaler=None):
    """Validate a pre-fitted bundle in the feature space used for training.

    If `scaler` is given, its mean and scale must exactly match the bundle's: combining directions
    fitted in different standardized spaces would change the meaning of their joint span.
    The original bundle is returned without refitting or changing its qualification scores.
    """
    if not isinstance(directions, Directions):
        raise ValueError('directions must be a Directions instance')
    mean = np.asarray(directions.scaler.mean, dtype=np.float64)
    scale = np.asarray(directions.scaler.scale, dtype=np.float64)
    if (mean.shape != (n_features,) or scale.shape != (n_features,) or
            not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError('direction standardizer must have finite mean and positive scale matching feature width')
    if scaler is not None and (not np.array_equal(mean, scaler.mean) or
                               not np.array_equal(scale, scaler.scale)):
        raise ValueError('all pre-fitted directions must share identical standardizer mean and scale')
    if not directions.variants:
        raise ValueError('directions must contain at least one variant')
    for name, values in directions.variants.items():
        basis = np.atleast_2d(np.asarray(values, dtype=np.float64))
        if (basis.ndim != 2 or basis.shape[1] != n_features or not len(basis) or
                not np.isfinite(basis).all()):
            raise ValueError(f'direction variant {name!r} must be a finite nonempty row basis matching feature width')
        if not np.allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-5):
            raise ValueError(f'direction variant {name!r} must have orthonormal rows')
    for name, values in directions.bases.items():
        base = np.asarray(values)
        if base.shape != (n_features,) or not np.isfinite(base).all():
            raise ValueError(f'qualification base {name!r} must be a finite vector matching feature width')
        if name not in directions.families:
            raise ValueError(f'qualification base {name!r} has no direction family')
    if any(name not in directions.families for name in directions.qualification):
        raise ValueError('qualification scores must refer to known direction families')
    if directions.task_direction is not None:
        task = np.asarray(directions.task_direction)
        if task.shape != (n_features,) or not np.isfinite(task).all():
            raise ValueError('task direction must be a finite vector matching feature width')
    return directions


def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm <= 1e-12:
        raise InsufficientData('zero or nonfinite direction')
    return v / norm


def orthonormalize(rows, against=None):
    """Gram-Schmidt in row order, twice, optionally against an orthonormal `against` basis."""
    out = []
    for row in np.asarray(rows, dtype=np.float64):
        r = row.copy()
        for _ in range(2):
            if against is not None:
                r -= (against @ r) @ against
            for q in out:
                r -= (q @ r) * q
        out.append(unit(r))
    return np.stack(out)


def joint_span(*bases):
    """Orthonormal basis for the union of confound spans, keeping independent rows in input order.

    Overlapping spans need fewer rows than the sum of their ranks. Zero or numerically dependent
    rows are skipped; an entirely zero span is undefined.
    """
    if not bases:
        raise InsufficientData('the joint span needs at least one direction')
    stacked = np.vstack([np.atleast_2d(np.asarray(b, dtype=np.float64)) for b in bases])
    if stacked.ndim != 2 or not np.isfinite(stacked).all():
        raise InsufficientData('joint span directions must be finite row bases')
    out = []
    for row in stacked:
        norm = np.linalg.norm(row)
        if norm <= 1e-12:
            continue
        r = row / norm
        for _ in range(2):
            for q in out:
                r -= (q @ r) * q
        if np.linalg.norm(r) > 1e-12:
            out.append(unit(r))
    if not out:
        raise InsufficientData('the joint span contains no nonzero direction')
    return np.stack(out)


def stratified_dom(X, labels, strata, min_cell=5):
    """Equal-weighted mean of the within-stratum gaps of `labels`, plus the matched difference rows.

    Each difference row is one label-positive row minus its stratum's label-negative mean: the
    pseudo-pairs the span estimators read. Strata with a cell under `min_cell` rows are skipped.
    """
    gaps, differences = [], []
    for level in (0, 1):
        p, n = X[(strata == level) & (labels == 1)], X[(strata == level) & (labels == 0)]
        if min(len(p), len(n)) >= min_cell:
            gaps.append(p.mean(0) - n.mean(0))
            differences.append(p - n.mean(0))
    if not gaps:
        raise InsufficientData('no stratum has both cells at min_cell rows')
    return np.mean(gaps, 0), np.concatenate(differences)


def dom_svd(differences, rank, first=None):
    """The mean difference (or `first`) then the top rank - 1 principal directions of what is left.

    The mean is taken out and held before the SVD, so the span always contains the displacement and
    the extra atoms only add what the mean missed.
    """
    if min(differences.shape) < rank:
        raise InsufficientData('fewer difference rows or features than the rank')
    mean = unit(differences.mean(0))
    if rank == 1:
        return (mean if first is None else unit(first))[None]
    centred = differences - differences.mean(0)
    residual = centred - np.outer(centred @ mean, mean)
    _, s, vh = np.linalg.svd(residual, full_matrices=False)
    if np.count_nonzero(s > max(residual.shape) * np.finfo(float).eps * s[0]) < rank - 1:
        raise InsufficientData('the differences do not vary in enough directions past their mean')
    first = mean if first is None else first
    return np.vstack([first, orthonormalize(vh[:rank - 1], against=first[None])])


def paired_svd(differences, rank):
    """Top singular directions of the uncentred differences (centring would subtract the DoM itself)."""
    if min(differences.shape) < rank:
        raise InsufficientData('fewer difference rows or features than the rank')
    return orthonormalize(np.linalg.svd(differences, full_matrices=False)[2][:rank])


def pls(Z, C, rank):
    """Partial least squares directions against the binary label C; the first is the pooled DoM."""
    x = Z - Z.mean(0)
    y = np.where(C == 1, 1.0, -1.0)
    y = y - y.mean()
    found = []
    for _ in range(rank):
        w = unit(x.T @ y)
        t = x @ w
        tt = max(t @ t, 1e-12)
        x = x - np.outer(t, x.T @ t / tt)
        y = y - t * (y @ t / tt)
        found.append(w)
    return orthonormalize(found)


def fisher_in_span(S, labels):
    """Fisher's discriminant in span coordinates: within-class covariance inverse times the mean gap."""
    m1, m0 = S[labels == 1].mean(0), S[labels == 0].mean(0)
    centred = np.vstack([S[labels == 1] - m1, S[labels == 0] - m0])
    covariance = centred.T @ centred / len(centred)
    if np.linalg.cond(covariance) > 1e12:
        raise InsufficientData('singular within-class covariance in the span')
    return np.linalg.solve(covariance, m1 - m0)


def ray(X, Z, labels, strata, scaler, rank=RAY_RANK, min_cell=5):
    """Denoised DoM: the rank-k DoM-SVD span (built on raw features), collapsed to one direction by
    Fisher's discriminant of `labels` inside it, signed to agree with the standardized DoM."""
    gap, differences = stratified_dom(X, labels, strata, min_cell)
    basis = orthonormalize(dom_svd(differences, rank, first=unit(gap)) / scaler.scale)
    direction = unit(fisher_in_span(Z @ basis.T, labels) @ basis)
    reference, _ = stratified_dom(Z, labels, strata, min_cell)
    return -direction if direction @ reference < 0 else direction


def off_task(u, t):
    """u rotated in the (u, t) plane to be orthogonal to the task direction t (cosine 0)."""
    return unit(u - (u @ t) * t)


def fit_directions(X, task, confound, min_cell=5, span_rank=SPAN_RANK, ray_rank=RAY_RANK, scaler=None):
    """Fit every candidate direction on construction rows X (n, d) with binary task and confound labels.

    Fit on a sample balanced over the task x confound cells (`balanced_construction`), never on
    validation or test rows. Pass a shared `scaler` when fitting directions for multiple confounds
    on the same construction sample. Undefined variants are recorded in `dropped` rather than raised.
    """
    X = np.asarray(X, dtype=np.float64)
    T, C = np.asarray(task).astype(np.int64), np.asarray(confound).astype(np.int64)
    if X.ndim != 2 or T.shape != (len(X),) or C.shape != (len(X),) or not np.isfinite(X).all():
        raise ValueError('X must be a finite (n, d) matrix with aligned binary task and confound labels')
    scaler = Standardizer.fit(X) if scaler is None else scaler
    Z = scaler(X)
    out = Directions(scaler)

    gu, differences = stratified_dom(Z, C, T, min_cell)          # confound gap within task strata
    u = unit(gu)
    out.variants['plain'] = u[None]
    out.bases['plain'] = u
    out.families['plain'] = ['plain', 'pl_000']
    try:
        t = unit(stratified_dom(Z, T, C, min_cell)[0])            # task gap within confound strata
    except InsufficientData as exc:
        t = None
        out.dropped['task_direction'] = str(exc)
    out.task_direction = t
    if t is not None:
        out.variants['pl_000'] = off_task(u, t)[None]

    out.families['ray'] = ['ray', 'ry_000']
    try:
        r = ray(X, Z, C, T, scaler, ray_rank, min_cell)
        out.variants['ray'] = r[None]
        out.bases['ray'] = r
        tr = ray(X, Z, T, C, scaler, ray_rank, min_cell)
        pooled = Z[T == 1].mean(0) - Z[T == 0].mean(0)
        tr = -tr if tr @ pooled < 0 else tr
        out.variants['ry_000'] = off_task(r, tr)[None]
    except InsufficientData as exc:
        out.dropped.setdefault('ray', str(exc))

    spans = {'dsvd': lambda: orthonormalize(dom_svd(differences, span_rank)),
             'psvd': lambda: paired_svd(differences, span_rank),
             'pls': lambda: pls(Z, C, span_rank)}
    for name, build in spans.items():
        tag = f'{name}{span_rank}'
        out.families[tag] = [tag, tag + '_000']
        out.bases[tag] = u                                         # spans qualify through the plain direction
        try:
            span = build()
            out.variants[tag] = span
            if t is not None:
                out.variants[tag + '_000'] = orthonormalize(span, against=t[None])
        except InsufficientData as exc:
            out.dropped[tag] = str(exc)
    return out


def within_task_auroc(scores, task, confound):
    """Mean over the two task strata of the confound AUROC of `scores`; None if a stratum lacks a class."""
    from .metrics import rank_auc
    values = [rank_auc(confound[task == k], scores[task == k]) for k in (0, 1)]
    return None if None in values else float(np.mean(values))


def qualify(directions, X_validation, task, confound, *, overwrite=True):
    """Score each family's base direction on validation: does it read the confound within each task stratum?

    A family below `QUALIFY_THRESHOLD` (0.70) has not located the confound, and penalizing it would
    only add noise; `Directions.qualified()` leaves it out of the sweep.
    Set `overwrite=False` to fill missing family scores while preserving explicitly supplied scores.
    """
    Z = directions.scaler(X_validation)
    T, C = np.asarray(task).astype(np.int64), np.asarray(confound).astype(np.int64)
    for family, base in directions.bases.items():
        if not overwrite and family in directions.qualification:
            continue
        directions.qualification[family] = within_task_auroc(Z @ base, T, C)
    return directions.qualification


def balanced_construction(task, confound, groups=None, cap_per_cell=None, seed=0):
    """Row indices for a construction sample with equal counts in the four task x confound cells.

    With `groups` (patient or group ids) one row per group is kept first, so no patient is counted
    twice. The cell size is the smallest cell's, optionally capped.
    """
    return balanced_construction_multi(task, np.asarray(confound)[:, None], groups, cap_per_cell, seed)


def balanced_construction_multi(task, confounds, groups=None, cap_per_cell=None, seed=0):
    """Row indices for a construction sample balanced across all 2^(1+m) task x confound cells.

    `confounds`: (n, m) binary array. With `groups`, one row per patient/group is kept first.
    """
    T = np.asarray(task).astype(np.int64)
    C = np.asarray(confounds).astype(np.int64)
    if C.ndim == 1:
        C = C[:, None]
    if C.shape[0] != len(T):
        raise ValueError('confounds must have shape (n, m) aligned with task')
    rng = np.random.default_rng(seed)
    rows = np.arange(len(T))
    if groups is not None:
        groups = np.asarray(groups)
        shuffled = rng.permutation(rows)
        _, first = np.unique(groups[shuffled], return_index=True)
        rows = np.sort(shuffled[first])
    bits = np.column_stack([T, C])
    cells = []
    for combo in itertools.product((0, 1), repeat=bits.shape[1]):
        mask = np.all(bits[rows] == combo, axis=1)
        cells.append(rows[mask])
    per_cell = min(len(cell) for cell in cells)
    if cap_per_cell is not None:
        per_cell = min(per_cell, cap_per_cell)
    if per_cell == 0:
        raise InsufficientData('a task x confound cell is empty')
    return np.sort(np.concatenate([rng.choice(cell, per_cell, replace=False) for cell in cells]))


def counterfactual_dom_svd(original, counterfactuals, group_ids=None, rank=SPAN_RANK):
    """Rank-k DoM-SVD span from paired counterfactual activations (as in MAIRA-2's 8-device noun swaps).

    `original` and `counterfactuals` are aligned (N, d) arrays or tensors. When multiple counterfactuals
    belong to the same source example (`group_ids`), their differences are averaged per source first so
    no rank is spent on which replacement was substituted. Returns an orthonormal (rank, d) basis in the
    same container type (float32 tensor if given tensors, else float64 ndarray).
    """
    is_tensor = torch.is_tensor(original) or torch.is_tensor(counterfactuals)
    device = original.device if torch.is_tensor(original) else (counterfactuals.device if torch.is_tensor(counterfactuals) else None)
    orig = original.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(original) else np.asarray(original, dtype=np.float64)
    cf = counterfactuals.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(counterfactuals) else np.asarray(counterfactuals, dtype=np.float64)
    if orig.ndim != 2 or orig.shape != cf.shape:
        raise ValueError('original and counterfactuals must have the same (N, d) shape')
    diff = orig - cf
    if group_ids is not None:
        gids = group_ids.detach().cpu().numpy() if torch.is_tensor(group_ids) else np.asarray(group_ids)
        if len(gids) != len(diff):
            raise ValueError('group_ids must align with original and counterfactuals')
        diff = np.stack([diff[gids == g].mean(0) for g in np.unique(gids)])
    basis = orthonormalize(dom_svd(diff, rank))
    if is_tensor:
        return torch.as_tensor(basis, dtype=torch.float32, device=device)
    return basis


def prompt_contrast_direction(positive, negative):
    """Unit mean-shift direction v and neutral-prompt baseline coordinate from paired prompt activations.

    Used for prompt-mediated confounds such as CheXOne's history direction v_hist: the same input and
    fixed output text are teacher-forced under a confound-triggering prompt (`positive`) and a neutral
    prompt (`negative`), and residual states are averaged over output tokens to give aligned (N, d) rows.

    Returns (v, neutral_mean) where v is unit-norm (d,) and neutral_mean = mean(negative @ v).
    """
    is_tensor = torch.is_tensor(positive) or torch.is_tensor(negative)
    device = positive.device if torch.is_tensor(positive) else (negative.device if torch.is_tensor(negative) else None)
    pos = positive.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(positive) else np.asarray(positive, dtype=np.float64)
    neg = negative.detach().cpu().numpy().astype(np.float64) if torch.is_tensor(negative) else np.asarray(negative, dtype=np.float64)
    if pos.ndim != 2 or pos.shape != neg.shape:
        raise ValueError('positive and negative must have the same (N, d) shape')
    v = unit((pos - neg).mean(0))
    neutral_mean = float((neg @ v).mean())
    if is_tensor:
        return torch.as_tensor(v, dtype=torch.float32, device=device), neutral_mean
    return v, neutral_mean
