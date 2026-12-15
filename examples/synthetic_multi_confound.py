"""Joint two-confound CIFT on synthetic frozen features.

A binary task co-occurs with two weakly correlated confounds (A and B). Penalizing only A leaves the
head leaning on B; penalizing only B leaves it leaning on A; penalizing their joint span removes both
simultaneously, improving eight-cell balanced AUROC and all-inconsistent accuracy over either single
penalty alone (matching Section "Tasks with two confounds" in the paper).

    python examples/synthetic_multi_confound.py
"""
import numpy as np

from cift import Config, run_cift_multi


def make(n, agree_a, agree_b, d=64, seed=0):
    rng = np.random.default_rng(seed)
    task = rng.integers(0, 2, n)
    ca = np.where(rng.random(n) < agree_a, task, 1 - task)
    cb = np.where(rng.random(n) < agree_b, task, 1 - task)
    X = rng.standard_normal((n, d))
    X[:, 0] += 0.9 * (2 * task - 1)
    X[:, 1] += 2.2 * (2 * ca - 1)
    X[:, 2] += 2.2 * (2 * cb - 1)
    X = X @ np.random.default_rng(42).standard_normal((d, d)) / np.sqrt(d)
    return X.astype(np.float32), task, np.column_stack([ca, cb])


if __name__ == '__main__':
    Xtr, Ttr, Ctr = make(4000, agree_a=0.85, agree_b=0.85, seed=1)
    Xva, Tva, Cva = make(2000, agree_a=0.85, agree_b=0.85, seed=2)
    Xte, Tte, Cte = make(4000, agree_a=0.50, agree_b=0.50, seed=3)

    cfg = Config(lrs=(1e-2,), epochs=15, tuning_seeds=(0,), refit_seeds=(1, 2),
                 erase_variants=('plain', 'pl_000', 'dsvd4'), gradinput_variants=('plain',),
                 lambdas={'erase': (0.3, 1.0, 3.0), 'gradinput': (0.03, 0.1)})
    res = run_cift_multi(Xtr, Ttr, Ctr, Xva, Tva, Cva, names=('A', 'B'), config=cfg, device='cpu', verbose=False)
    print(res.summary())
    for arm in ('erm', 'A', 'B', 'both'):
        m = res.evaluate(Xte, Tte, Cte, which=arm)
        print(f"test {arm:4s}: 8-cell balanced AUROC {m['balanced_auroc']:.3f}  "
              f"all-inconsistent acc {m['all_inconsistent_accuracy']:.3f}  "
              f"worst-group acc {m['worst_group_accuracy']:.3f}")
