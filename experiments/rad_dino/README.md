# RAD-DINO classifiers across 222 naturally confounded MIMIC-CXR pairs

This experiment evaluates concept-invariant fine-tuning (CIFT) on linear diagnostic heads built on frozen [RAD-DINO](https://huggingface.co/microsoft/rad-dino) (ViT-B) representations across **222 naturally confounded task–confound pairs** in MIMIC-CXR (160 co-occurring findings, 44 devices, 12 demographic attributes, 6 acquisition settings; 11 starting pairs predate the literature review and have no review citation on record).

All 222 pairs—including odds ratios, per-cell patient and image counts across construction/training/validation/test splits, qualification AUROCs, literature citations, selected hyperparameters, and per-pair test deltas—are distributed in [`pairs.csv`](pairs.csv). In `pairs.csv`, `kept == True` marks the **181 retained pairs**; the 41 rows with `kept == False` consist of the 36 pairs with `predicted_validation_gain <= 0.01` plus the 5 pairs with `predicted_validation_gain > 0.01` excluded post-test after radiologist clinical review (reported separately below).

## Setup

- **Representation $x \in \mathbb{R}^{1536}$:** Final-layer CLS token concatenated with the mean of the $37 \times 37$ patch tokens from frozen RAD-DINO (518 px shortest edge, center-cropped, linearly windowed to 8 bits), standardized using the balanced construction sample.
- **Construction sample:** Balanced across the four $(T, C)$ cells, strictly one image per patient (median 824 patients, 206 per cell across the 181 retained pairs; 786 total across all 222). All candidate directions and concept erasers (LEACE, INLP) are fitted on this sample.
- **Ten DoM directions (`cift.directions`):** `plain` (stratified DoM), `ray` (denoised DoM), and three rank-4 spans (`dsvd4`, `psvd4`, `pls4`), each with and without projecting out the target-finding direction (`*_000`). A family qualifies when its base direction separates the confound within each task class on validation at mean AUROC $> 0.70$.
- **Training & selection (`cift.select`):** Two-logit linear head trained on a natural sample of up to 8,192 training patients (AdamW, weight decay 0.01, 200 epochs, batch size 64, 2-epoch warm-up + cosine decay). Sweeps $\text{lr} \in \{10^{-3}, 10^{-5}\}$, erasure $\lambda \in \{0.01, 0.03, 0.1, 0.3, 1, 3\}$ (10 directions), and gradient $\times$ input $\lambda \in \{3\times 10^{-4}, \dots, 0.1\}$ (4 rank-1 directions) over 3 tuning seeds (168 configs/pair vs. 2–24 for baselines); selects on mean balanced validation AUROC and refits at 3 fresh seeds (seeds 3–5).
- **Confound amplification (`cift.metrics.amplification`):** Natural confounding is moderate (median 5.4 pp label imbalance across 222 pairs; 5.3 pp across 181 retained), yet unpenalized heads amplify absolute confound imbalance in **160/181** retained pairs by a median of **+4.1 pp** (+3.0 co-occurring findings, +9.8 devices, +10.8 demographics, +44.9 acquisition). For pneumothorax $\times$ chest tube, tube prevalence rises from 37% vs. 3% in labels to 41% vs. 1% in unpenalized predictions.
- **Exploratory pre-training gain predictor & keep rule (`cift.diagnostics`):** Before penalized training, three validation diagnostics on an unpenalized head—erasable gap ($G$), headroom ($H$), and confound dependence ($D$), chosen via forward selection among 90 candidates on validation gains of these same 222 pairs—predict reference-arm validation balanced-AUROC gain with leave-one-confound-out Spearman $\rho = 0.76$ ($R^2 = 0.54$; test refit $\rho = 0.76, R^2 = 0.55$). Keeping pairs with predicted gain $> 0.01$ retains 186 pairs (181 after excluding 5 co-occurring-finding pairs flagged during clinical review).

## Headline results

`measure_diagnostics` follows two distinct validation protocols. For $G$ and $H$, pass patient IDs as `val_groups` to reproduce the selection/measurement patient split. For $D$, learning rate is selected on full-validation mean balanced AUROC (then natural AUROC and accuracy); checkpoints use natural AUROC (then accuracy). Fresh ERM seeds 3–5 are refitted and their mean margin is scored on all validation rows. `D_per_seed` is a separate statistic. Supply the same natural training rows and construction standardizer as the reference run; `directions=` can reuse that standardizer and its fitted directions. To reproduce the original $H$ sample exactly, supply `balanced_training=(X_balanced, task_balanced, confound_balanced)`. Otherwise the generic array sampler draws a separate largest balanced sample from the construction pool (or training rows when no pool is supplied).

Medians of paired test changes relative to the unpenalized head (3 fresh seeds; accuracies at zero margin unless noted):

| Cohort / Method | Pairs | $\Delta$ Bal. AUROC | $\Delta$ Nat. AUROC | $\Delta$ Incons. Acc. (pts) | $\Delta$ WGA (pts) |
|---|---:|---:|---:|---:|---:|
| CIFT — all qualified | 222 | **+0.024** (214/222) | +0.002 | +8.8 | +8.9 |
| CIFT — kept by predictor | 186 | **+0.029** (184/186) | +0.003 | +10.3 | +10.6 |
| &emsp;Excluded after clinical review | 5 | +0.022 | −0.001 | +6.5 | +8.9 |
| **CIFT — retained (main)** | **181** | **+0.029** (179/181) | **+0.003** | **+10.5** (180/181) | **+10.7** |
| CIFT — not kept | 36 | +0.005 | 0.000 | +2.5 | +1.6 |
| LEACE | 181 | +0.022 | −0.005 | +10.5 | — |
| INLP | 181 | +0.011 | 0.000 | +4.5 | — |
| Adversarial head | 181 | +0.016 | −0.001 | +7.3 | — |
| RR-ClArC | 181 | +0.018 | −0.004 | +7.4 | — |
| Balanced-data ERM (reference) | 181 | +0.034 | −0.008 | — | — |

- By confound type (181 retained): median $\Delta$ balanced AUROC is **+0.059** (devices, 42), **+0.029** (acquisition, 3), **+0.024** (co-occurring findings, 128), and **+0.021** (demographics, 8).
- Natural-AUROC preservation holds on aggregate (median **+0.003** across 181 retained, improved in 117/181; natural AUROC decreased in 64/181 pairs, by up to **−0.063** on pneumothorax $\times$ subcutaneous air).

## Search, ridge regularization, direction, and sample-size controls

- **Prespecified CIFT (2 configs, matching LEACE):** Fixed denoised DoM $\perp$ (`ry_000`) at $\lambda = 1$ retains **+0.022** balanced AUROC and **+0.005** natural AUROC.
- **Tuned L2 ridge (24 configs) & Ridge + CIFT (24 + 25 configs):** Tuned ridge matches searched CIFT's balanced-AUROC gain (**+0.031** vs. **+0.029**, paired diff `−0.001 [−0.004, +0.004]`) with **+0.012** natural AUROC, but leaves higher confound dependence ($D$: `−0.085` vs. `−0.110`, paired diff `−0.022 [−0.029, −0.009]`) and higher confound weight (CIFT cuts confound weight further than an independently trained ridge in **170/181** pairs). Adding CIFT atop each pair's tuned ridge yields **+0.041** balanced AUROC (**+0.008** `[+0.006, +0.011]` above ridge alone in **155/181** pairs) and lower $D$ in **170/181** at **−0.001** natural AUROC. At validation-re-tuned prevalence-matched cutoffs (needed because ridge shrinks margins and under-calls at zero threshold), confound-inconsistent accuracy rises +7.7 (LEACE), +6.6 (CIFT), +4.4 (RR-ClArC), +4.3 (adversarial), +2.5 (INLP), +6.3 (ridge), and +8.9 (ridge + CIFT).
- **Sensitivity analysis on a ridge-regularized base:** Adding jointly tuned L2 ridge ($\lambda_r \in \{0.03, \dots, 10\}$) to every arm keeps 97/222 pairs under the keep rule; searched CIFT still adds **+0.017** `[+0.015, +0.023]` balanced AUROC (93/97, natural `+0.000`, re-tuned incons. acc. `+3.4` pts in 94/97) and prespecified CIFT adds **+0.013** (91/97, natural `+0.002`), ahead of RR-ClArC (`+0.014`, `−0.004`), LEACE (`+0.011`, `−0.011`), INLP (`+0.008`, `−0.003`), and adversarial (`+0.006`, `−0.004`), matching balanced training (`+0.018`, `−0.007` natural).
- **Direction & $\lambda$ trade-off (Fig. 3B, 171 of 186 pre-exclusion pairs):** Finding-orthogonalized single directions (`DoM` $\perp$, `dDoM` $\perp$) are the only candidates improving both balanced and natural validation AUROC simultaneously. Restricting selection to the 4 single directions matches all 10 in overall median test gain (`+0.0292` vs. `+0.0292`, 181/181 vs. 179/181), while spans add `+0.0431` vs. `+0.0367` on the 63 pairs choosing a span.
- **Head-training sample scaling vs. rebalancing (Fig. 3A):** Across nested natural (up to median 35,114 patients) vs. balanced (up to median 824) training samples, CIFT outperforms balanced downsampling below ~1,000 confound-inconsistent head-training patients **conditional on the fixed confound direction estimated on each pair's separate balanced construction sample (median 824 patients)**.

## Mechanistic verification (`cift.diagnostics`, `cift.attribution`)

- **Weight readings (Fig. 3C–D):** Normalized head weight along the plain DoM confound direction drops in **181/181** pairs (median $0.139 \to 0.028$) and target-finding weight rises in **152/181** ($0.168 \to 0.191$).
- **Grad-CAM & ROAD faithfulness (Fig. 3E–G):** Centred Grad-CAM on RAD-DINO's $37 \times 37$ patch grid (with the two high-norm top-corner patches zeroed) passes ROAD in **218/222** pairs (**178/181** retained): removing the top 10% of patches drops unpenalized margin by **0.56** validation SDs (top 50%: **1.26** SDs), whereas random removal costs nothing until 70% (**−0.03** at 10%, **−0.05** at 50%). Visual difference maps (four example pairs, a 26-pair supplementary gallery, and four ridge-comparison galleries) show decreased attribution along devices and confounding organs and increased attribution over target lung fields.

## Dataset access

MIMIC-CXR and Chest ImaGenome require PhysioNet credentialed access and data use agreements and are not distributed here:

- **MIMIC-CXR-JPG / DICOM:** [physionet.org/content/mimic-cxr](https://physionet.org/content/mimic-cxr/)
- **Chest ImaGenome:** [physionet.org/content/chest-imagenome](https://physionet.org/content/chest-imagenome/)
- **RAD-DINO encoder:** [huggingface.co/microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino)

Full clinical dataset preprocessing and cluster sweep scripts are coming soon. Once you have extracted frozen embeddings, [`cift.run_cift`](../../cift/select.py) (with optional `construction=(X_pool, T_pool, C_pool, groups_pool)` for separate direction-construction and head-training budgets), [`cift.baselines`](../../cift/baselines.py) (LEACE, INLP, adversarial head, RR-ClArC), and [`cift.diagnostics`](../../cift/diagnostics.py) implement the reusable training, baseline, and evaluation algorithms (see [`examples/synthetic.py`](../../examples/synthetic.py)).
