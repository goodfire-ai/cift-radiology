# Joint multi-confound mitigation (19 two-confound tasks)

Clinical tasks frequently co-occur with multiple overlapping confounds simultaneously (e.g., pulmonary edema with both pleural effusion and an enlarged cardiac silhouette; pneumothorax with both chest tubes and subcutaneous air). This experiment tests whether penalizing the joint orthonormal span of two confound directions mitigates both confounds at once.

## Protocol

- **Screening:** From all 472 pairs of kept confounds sharing a task across 35 tasks (446 fitted), we trained an eight-cell natural unpenalized head (capped at 8,192 patients) and required each confound's conditional accuracy gap (averaged across strata of the other confound) to have a 95% patient-bootstrap lower bound $> 0$ (210 passed), with $\ge 30$ patients per cell in the eight-cell balanced construction and $\ge 100$ task positives (129 robust groups over 19 tasks). Selecting the strongest pair per task with confound correlation $|r| < 0.3$ yielded **19 tasks** (strongly correlated confounds remain an open test).
- **Joint span CIFT (`cift.run_cift_multi`):** Construction samples are balanced across all eight $(T, C_A, C_B)$ cells, setting one shared feature standardizer. All 10 DoM directions are fitted per confound, and joint penalization projects out their combined orthonormal span (`cift.joint_span`) simultaneously in Eq. (1). Hyperparameters are selected by mean eight-cell balanced validation AUROC over 3 tuning seeds and refitted at 3 fresh seeds (seeds 3–5). Confound A/B ordering is assigned by seeded coin flip.

## Results

Means $\pm$ s.e.m. across the 19 two-confound tasks on held-out test sets (relative to the unpenalized head):

| Arm / Penalty target | $\Delta$ 8-cell Bal. AUROC | Tasks $> 0$ | $\Delta$ All-Incons. Acc. (pts) | Tasks $> 0$ |
|---|---:|---:|---:|---:|
| Confound A alone | $+0.013 \pm 0.003$ | 17 / 19 | $+6.9 \pm 1.3$ | 18 / 19 |
| Confound B alone | $+0.011 \pm 0.003$ | 15 / 19 | $+6.5 \pm 1.4$ | 18 / 19 |
| **Both jointly (`cift.run_cift_multi`)** | **$+0.021 \pm 0.004$** | **19 / 19** | **$+11.1 \pm 1.5$** | **19 / 19** |
| 8-cell balanced-sample ERM (reference) | $+0.004 \pm 0.006$ | — | $+20.8 \pm 1.7$ | — |

Joint penalization changes natural AUROC by $-0.003 \pm 0.002$ and outperforms the stronger single-confound penalty on **11/19** tasks per metric (mean $+0.003$ balanced AUROC, $+1.5$ pts all-inconsistent accuracy over the stronger single penalty), while trailing it on **8/19** tasks—typically where a single confound accounted for most of the gain.

See [`examples/synthetic_multi_confound.py`](../../examples/synthetic_multi_confound.py) for a self-contained CPU demonstration using `cift.run_cift_multi`. MIMIC-CXR scripts are coming soon. See [dataset access](../rad_dino/README.md#dataset-access) for MIMIC-CXR and Chest ImaGenome requirements.
