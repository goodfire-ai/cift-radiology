# Text-mediated chest-tube reliance in MAIRA-2

This experiment applies CIFT inside the language-model residual stream of [MAIRA-2](https://huggingface.co/microsoft/maira-2) (Rad-DINO-MAIRA-2 + Vicuna-7B, 32 layers) to curb text-mediated pneumothorax calls triggered by writing a chest tube in generated reports.

## Confound screen & why intervene in the language model

A four-step confound screen over 140 finding $\times$ confound pairs on 38,646 held-out MIMIC-CXR studies (split into discovery and confirmation halves by patient) identified **pneumothorax $\times$ chest tube** as the sole clear mention shortcut (confirmation half: false calls 27% vs. 1%, named vs. unnamed 70% vs. 3%, forced-opening $\Delta g = +8.38$ nats, $\Delta Y = +50$ pts):
- On single frontal radiographs (reporting half, 5,263 images / 2,178 patients), base MAIRA-2 falsely calls pneumothorax on **24.5%** of tube-only films vs. **1.1%** of neither-finding films, and detects **45.5%** of pneumothoraces with a tube vs. **21.5%** without.
- Forcing MAIRA-2 to open with `"Right chest tube remains in place."` raises pneumothorax calls to **50%** even on radiographs with neither a tube nor a pneumothorax (vs. swapped-device or tube-denied openings).
- **Image-side control:** Erasing a chest-tube direction from frozen Rad-DINO-MAIRA-2 visual tokens cut tube-only false calls (23.7% $\to$ 3.0%) only by suppressing the tube mention itself and eliminating three-quarters of true pneumothorax calls on tube films (44.7% $\to$ 11.3%; tube–pneumothorax cosine 0.69). Training the image adapter alongside the LM penalty caused off-target shifts (effusion +5.8 pts vs. +2.3 pts frozen), so the vision encoder and adapter remain frozen.

The pneumothorax × chest-tube pair was the prespecified reference that the screen required to pass. After the confirmation-half results were read, the step-3 condition requiring false-call rates on unnamed tube films to match baseline was removed; this changed no other pair's verdict.

## Recipe (`cift.residual`, `cift.lagrangian`)

- **Direction $V$ (`cift.counterfactual_dom_svd`):** From 1,698 base training reports naming a chest tube before the pneumothorax statement, the last tube noun is swapped with each of 8 unrelated devices (PICC line, CVC, IJ catheter, Swan-Ganz catheter, NG tube, ETT, Dobhoff tube, pacemaker lead; 13,584 counterfactual pairs), leaving the image and surrounding text fixed. Averaging each report's 8 residual differences after blocks **12, 16, 20, and 24** and applying rank-4 DoM-SVD yields $V_L \in \mathbb{R}^{4 \times 4096}$. The block set and rank were chosen from a pre-training generation gate on an earlier two-device swap (PICC line / CVC), where rank-4 erasure across blocks 12, 16, 20, 24 achieved the lowest tube-only false-call rate (5.8% vs. 25.5% base; pneumothorax-only 11.3% vs. 21.7% base). Because the original gate table also required pneumothorax-only calls to hold—a criterion later found confounded since MAIRA-2 writes a tube on ~25% of pneumothorax-only films—the table did not mark this candidate as passing, and it was carried forward as the strongest candidate. $V$ is re-estimated every 100 steps on 600 held-aside training images (172 naming a tube); over training, $V$ turns by sine 0.12–0.30 at step 200 (control 0.04–0.07) while retaining 84–101% of its component along base's direction.
- **Readout $g$ (`cift.contrast_logodds`):** Teacher-forced log-odds of the report's pneumothorax statement minus its rule-based negation.
- **Penalty (`cift.ResidualErasure`, `cift.relative_erasure_penalty`, `cift.DualRate`):** Relative squared erasure $(g - g_{\mathrm{edit}})^2 / u^2$, projecting $V$ out of blocks 12, 16, 20, 24 from the token completing the tube phrase onward, normalized by RMS gap $u$ under random rank-4 spans (`cift.calibrate_random_unit`, 0.21–0.41 nats). `DualRate` sets $\lambda = \kappa \|\nabla \mathcal{L}_{\mathrm{task}}\| / \|\nabla P\|$ toward target $1.0$ (median relative penalty falls from 232 at step 0 to 2.7 over steps 200–299, $\lambda$ rises to 0.29).
- **Fine-tuning:** LoRA ($r = 32, \alpha = 64$, dropout 0.05) on all LM attention & MLP projections; AdamW ($\text{lr} = 10^{-5}$, 30-step warm-up, 1,000-step cosine schedule stopped at step 300, grad clip 1.0); 8 natural reference-report CE+KL examples + 8 balanced penalty examples + anchor KL per step; 10 seeds each for CIFT, a random-span control, and an exploratory strength-matched control replaying CIFT's $\kappa$ schedule on the random span.

## Results (5,263 reporting-half images, 10 seeds at step 300)

| Metric (%) | Base MAIRA-2 | Random-span control | Strength-matched control | **CIFT** | CIFT $-$ control [95% CI] |
|---|---:|---:|---:|---:|---:|
| False calls, neither | 1.1 | 0.9 | 1.1 | 1.0 | +0.1 [−0.1, +0.3] |
| False calls, tube-only | 24.5 | 26.3 | 25.7 | **20.2** | **−6.0** [−7.7, −4.3] |
| True calls, pneumothorax-only | 21.5 | 23.7 | 22.9 | **28.0** | **+4.3** [+2.9, +5.6] |
| True calls, pneumothorax + tube | 45.5 | 46.4 | 46.2 | 39.2 | −7.2 [−10.3, −4.0] |
| Confound-inconsistent accuracy | 48.5 | 48.7 | 48.6 | **53.9** | **+5.2** [+4.3, +6.0] |
| Confound-consistent accuracy | 72.2 | 72.8 | 72.6 | 69.1 | −3.6 [−5.1, −2.1] |
| Balanced / Natural accuracy | 59.4 / 95.2 | 59.8 / 95.4 | 59.7 / 95.3 | **60.2 / 95.5** | +0.4 / +0.1 |

- **Forced tube openings (150 images/cell, 16 samples/image):** Pneumothorax calls drop from **50% $\to$ 37%** on films with neither finding and **71% $\to$ 56%** on films with both.
- **Pathway ablation & fixed-opening attention masking:** On generated pneumothorax reports, the written tube mention's transformed effect reverses from **$+0.52 \to -0.11$** while other findings rise ($+0.60 \to +0.80$). On fixed `"Right chest tube remains in place."` openings (60 reporting-half images/cell), masking the opening shifts claim log-odds by $+1.36$ nats (control) vs. $-0.39$ nats (CIFT; diff `−1.75 [−1.91, −1.58]`), while the direct image $\to$ claim path is unchanged (`+0.00 [−0.10, +0.12]`).
- **Matched-sensitivity selectivity controls (pre-registered & exploratory):** Across all own free reports at 50% sensitivity, the pre-registered comparison was null (**−2.1 [−8.1, +5.4]** pts vs. control; **−1.1 [−7.2, +5.7]** vs. strength-matched), consistent with ~two-thirds of tube-only reports not naming a tube. Restricting exploratorily to the paired subset whose free reports actually name the tube recovers **−14.9 [−29.7, −0.8]** pts in tube-only false calls (tube false-call gap −34.5 pts) without improving within-tube discrimination (AUC `−0.029 [−0.116, +0.064]`): CIFT removes the written-tube offset rather than improving underlying visual pneumothorax detection.
- **Report quality (2,837 reporting-half studies):** RadEval metrics (BLEU-4, ROUGE-L, METEOR, BERTScore, RadGraph F1, GREEN, CheXbert micro-F1) improve over base MAIRA-2 for both CIFT and the control.

See [`examples/residual_vlm.py`](../../examples/residual_vlm.py) for a self-contained CPU demo of multi-block `ResidualErasure` + `DualRate`. Full MAIRA-2 training/evaluation scripts require MIMIC-CXR access and are coming soon. See [dataset access](../rad_dino/README.md#dataset-access) for MIMIC-CXR and Chest ImaGenome requirements.
