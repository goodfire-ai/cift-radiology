"""CIFT on synthetic frozen features, end to end on a CPU in under a minute.

The task is written weakly and noisily along one axis; a confound (e.g. chest tube, scanner, site)
is written strongly along another and agrees with the label in 90% of training and validation rows.
First we measure the pre-training reliance diagnostics (G, H, D) before any penalized fit; then
`run_cift` estimates ten DoM directions, sweeps erasure and gradient-input penalties, and compares
test performance and weight readings against the unpenalized (ERM) head.

    python examples/synthetic.py
"""
import numpy as np

from cift import Config, measure_diagnostics, run_cift


def make(n, agree, d=64, seed=0):
    rng = np.random.default_rng(seed)
    task = rng.integers(0, 2, n)
    confound = np.where(rng.random(n) < agree, task, 1 - task)
    X = rng.standard_normal((n, d))
    X[:, 0] += 0.8 * (2 * task - 1)                 # the task: weak
    X[:, 1] += 2.5 * (2 * confound - 1)             # the confound: strong and clean
    X[:, 2:6] += 0.6 * (2 * confound - 1)[:, None]  # plus residual spread across a few axes
    X = X @ np.random.default_rng(99).standard_normal((d, d)) / np.sqrt(d)   # random rotation
    return X.astype(np.float32), task, confound


if __name__ == '__main__':
    Xtr, Ttr, Ctr = make(4000, agree=0.9, seed=1)
    Xva, Tva, Cva = make(1500, agree=0.9, seed=2)
    Xte, Tte, Cte = make(4000, agree=0.5, seed=3)     # confound independent of the label

    diag = measure_diagnostics(Xtr, Ttr, Ctr, Xva, Tva, Cva, lrs=(1e-2, 1e-3), seeds=(0,), epochs=15, device='cpu')
    print(f"Pre-training diagnostics: G={diag['G']:.3f}  H={diag['H']:.3f}  D={diag['D']:.3f}  "
          f"predicted gain={diag['predicted_gain']:+.3f} (keep={diag['keep']})")

    # A compact demo grid; omit `config` for the paper's default grid (200 epochs, 3 + 3 seeds).
    cfg = Config(lrs=(1e-2, 1e-3), epochs=15, tuning_seeds=(0,), refit_seeds=(1, 2),
                 lambdas={'erase': (0.1, 1.0, 3.0), 'gradinput': (0.01, 0.1)})
    result = run_cift(Xtr, Ttr, Ctr, Xva, Tva, Cva, config=cfg, device='cpu', verbose=False)
    print(result.summary())
    readings = result.readings(Xva)
    for which in ('erm', 'cift'):
        m = result.evaluate(Xte, Tte, Cte, which)
        r = readings[which]
        print(f"test {which:4s}: natural AUROC {m['natural_auroc']:.3f}  balanced AUROC {m['balanced_auroc']:.3f}  "
              f"inconsistent acc {m['inconsistent_accuracy']:.3f}  "
              f"reading(confound)={r['confound']:.3f}  reading(task)={r['task']:.3f}")
