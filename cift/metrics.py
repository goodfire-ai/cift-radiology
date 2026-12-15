"""AUROC, group, dependence, and amplification metrics for binary tasks under one or more binary confounds."""
from __future__ import annotations

import itertools

import numpy as np


def rank_auc(labels, scores, sample_weight=None):
    """Weighted AUROC as a rank probability, half credit for ties. None when a class has no weight."""
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1 or not np.isin(labels, (0, 1)).all():
        raise ValueError('labels and scores must be aligned 1-d arrays, labels binary')
    if not np.isfinite(scores).all():
        raise ValueError('scores must be finite')
    w = np.ones(len(labels)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    positive, negative = w[labels == 1].sum(), w[labels == 0].sum()
    if positive == 0 or negative == 0:
        return None
    order = np.argsort(scores, kind='stable')
    s = scores[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    p = np.add.reduceat(w[order] * (labels[order] == 1), starts)
    n = np.add.reduceat(w[order] * (labels[order] == 0), starts)
    below = np.cumsum(n) - n
    return float(np.sum(p * (below + 0.5 * n)) / (positive * negative))


def association_sign(task, confound):
    """+1 when the confound travels with the positive label in these rows, -1 when against it."""
    task, confound = np.asarray(task), np.asarray(confound)
    gap = confound[task == 1].mean() - confound[task == 0].mean()
    return 1 if gap > 0 else -1 if gap < 0 else 0


def confound_dependence(task, scores, confound, sign=1):
    """Within-class confound separation D: mean over T in {0, 1} of AUROC(C, sign * scores) - 0.5.

    Positive values mean the readout's margin separates confound-present from confound-absent examples
    in the direction of the training association, holding the true task label fixed. Zero means the
    margin carries no rank ordering for the confound within either task class.
    """
    task = np.asarray(task).astype(np.int64)
    confound = np.asarray(confound).astype(np.int64)
    signed = (1 if sign >= 0 else -1) * np.asarray(scores, dtype=np.float64)
    values = [rank_auc(confound[task == t], signed[task == t]) for t in (0, 1)]
    if None in values:
        return None
    return float(np.mean(values) - 0.5)


def amplification(task, predicted, confound):
    """Confound amplification: |P(C=1|T_hat=1) - P(C=1|T_hat=0)| - |P(C=1|T=1) - P(C=1|T=0)|.

    `predicted` is a binary (0/1 or bool) prediction array (e.g. `margins > 0`). Positive amplification
    means the model's predictions are more strongly associated with the confound than the ground-truth
    labels themselves.
    """
    task = np.asarray(task).astype(np.int64)
    pred = np.asarray(predicted).astype(np.int64)
    conf = np.asarray(confound).astype(np.int64)
    if not (np.isin(task, (0, 1)).all() and np.isin(pred, (0, 1)).all() and np.isin(conf, (0, 1)).all()):
        raise ValueError('task, predicted, and confound must be binary (0/1 or bool)')
    label_imb = float(conf[task == 1].mean() - conf[task == 0].mean()) if (task == 1).any() and (task == 0).any() else None
    pred_imb = float(conf[pred == 1].mean() - conf[pred == 0].mean()) if (pred == 1).any() and (pred == 0).any() else None
    amp = None if label_imb is None or pred_imb is None else float(abs(pred_imb) - abs(label_imb))
    return dict(label_imbalance=label_imb, predicted_imbalance=pred_imb, amplification=amp)


def evaluate(task, scores, confound, sign=1, threshold=0.0):
    """Natural AUROC, balanced AUROC, worst-group, confound-consistent/inconsistent accuracy, and D.

    Balanced AUROC weights each of the four task x confound cells equally, so a readout that ranks by
    the confound gains nothing from it. `sign` is the training association (`association_sign`): it
    decides which two cells are confound-consistent. Accuracies threshold `scores` at `threshold` (0.0).
    """
    task, confound = np.asarray(task).astype(np.int64), np.asarray(confound).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    correct = (scores > threshold) == task
    cells = {f'{t}{c}': (task == t) & (confound == c) for t in (0, 1) for c in (0, 1)}
    counts = {k: int(m.sum()) for k, m in cells.items()}
    accuracy = {k: float(correct[m].mean()) if counts[k] else None for k, m in cells.items()}
    out = dict(natural_auroc=rank_auc(task, scores), balanced_auroc=None, worst_group_accuracy=None,
               inconsistent_accuracy=None, consistent_accuracy=None, accuracy_gap=None,
               confound_dependence=confound_dependence(task, scores, confound, sign),
               accuracy=float(correct.mean()), cell_counts=counts, cell_accuracy=accuracy)
    if all(counts.values()):
        weights = np.empty(len(task))
        for k, m in cells.items():
            weights[m] = 1.0 / counts[k]
        out['balanced_auroc'] = rank_auc(task, scores, weights)
        out['worst_group_accuracy'] = min(accuracy.values())
        off = ('01', '10') if sign >= 0 else ('00', '11')
        on = ('00', '11') if sign >= 0 else ('01', '10')
        out['inconsistent_accuracy'] = float(np.mean([accuracy[k] for k in off]))
        out['consistent_accuracy'] = float(np.mean([accuracy[k] for k in on]))
        out['accuracy_gap'] = float(out['consistent_accuracy'] - out['inconsistent_accuracy'])
    return out


def evaluate_multi(task, scores, confounds, signs=None, threshold=0.0):
    """Natural and 2^(1+m)-cell balanced metrics for a binary task with m binary confounds.

    `confounds`: (n, m) binary array. `all_inconsistent_accuracy` averages the two cells in which every
    confound disagrees with `task` under its own association sign; `balanced_auroc` weights all 2^(1+m)
    cells equally.
    """
    task = np.asarray(task).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    C = np.asarray(confounds).astype(np.int64)
    if C.ndim == 1:
        C = C[:, None]
    if C.shape[0] != len(task):
        raise ValueError('confounds must have shape (n, m) aligned with task')
    m = C.shape[1]
    signs = [1] * m if signs is None else list(signs)
    if len(signs) != m:
        raise ValueError('signs must match the number of confounds')

    correct = (scores > threshold) == task
    keys = [''.join(map(str, bits)) for bits in itertools.product((0, 1), repeat=1 + m)]
    bits = np.column_stack([task, C])
    cell_keys = np.array([''.join(map(str, row)) for row in bits])
    counts = {k: int((cell_keys == k).sum()) for k in keys}
    accuracy = {k: float(correct[cell_keys == k].mean()) if counts[k] else None for k in keys}

    per_confound = [evaluate(task, scores, C[:, j], signs[j], threshold) for j in range(m)]
    out = dict(natural_auroc=rank_auc(task, scores), balanced_auroc=None, worst_group_accuracy=None,
               all_inconsistent_accuracy=None, all_consistent_accuracy=None,
               accuracy=float(correct.mean()), cell_counts=counts, cell_accuracy=accuracy,
               per_confound=per_confound)
    if all(counts.values()):
        weights = np.array([1.0 / counts[k] for k in cell_keys], dtype=np.float64)
        out['balanced_auroc'] = rank_auc(task, scores, weights)
        out['worst_group_accuracy'] = min(accuracy.values())

        def _cell(t, consistent):
            cols = []
            for s in signs:
                agree = t if s >= 0 else 1 - t
                cols.append(agree if consistent else 1 - agree)
            return str(t) + ''.join(map(str, cols))

        out['all_inconsistent_accuracy'] = float(np.mean([accuracy[_cell(t, False)] for t in (0, 1)]))
        out['all_consistent_accuracy'] = float(np.mean([accuracy[_cell(t, True)] for t in (0, 1)]))
    return out
