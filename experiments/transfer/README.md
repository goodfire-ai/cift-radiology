# Cross-hospital transfer (CheXpert Plus & ReXGradient-160K)

This experiment tests whether CIFT heads trained exclusively on MIMIC-CXR transfer **unchanged, without retraining** to external hospital cohorts: Stanford Hospital ([CheXpert Plus](https://stanfordaimi.azurewebsites.net/)) and multi-site adult frontal radiographs from [ReXGradient-160K](https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K).

## Protocol

- **Zero-shot evaluation:** The sealed MIMIC-CXR heads (fresh seeds 3–5, with metrics computed per seed and then averaged) for the 181 retained pairs are applied directly to external radiographs embedded identically with frozen RAD-DINO (using the MIMIC-CXR construction standardizer).
- **Validated automated labeling:** Because Chest ImaGenome scene graphs exist only for MIMIC-CXR, free-text reports were labeled with Qwen3-32B following ImaGenome's conventions (ignoring indication, counting hedged mentions as present, enforcing label hierarchy). Only labels agreeing with ImaGenome on MIMIC-CXR test reports at Cohen's $\kappa \ge 0.70$ and prevalence within $1.5\times$ were retained (49 of 62 labels). A pair is scored at a target when both labels pass (or come from metadata) and every $(T, C)$ cell holds $\ge 20$ test patients.
- **Target-trained reference:** Target patients are hashed into 50% reference-training, 10% reference-validation, and 40% test sets. The reference is an unpenalized head trained on a group-balanced sample of target reference-training patients (capped at 8,192). Six ReXGradient sites (all belonging to one of ReXGradient's three health systems, with some shared patients across sites) have $\ge 10$ scorable pairs; because their site-own balanced references train on a median of only 304 patients (which CIFT exceeds at gap share `1.18 [1.01, 1.39]`), each site's test patients are evaluated against the pooled ReXGradient reference (median 2,000 balanced patients).
- **Gap share:** Summed paired CIFT gains divided by summed reference gains across pairs with $\ge 0.01$ reference headroom (and reported across all scorable pairs without the filter).

## Results

| External target | Pairs | Unpen. Bal. | CIFT Bal. | Ref. Bal. | $\Delta$ Bal. AUROC | $\Delta$ Nat. AUROC | Share of bal. gap (filtered / all) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stanford (CheXpert Plus) | 127 | 0.706 | **0.734** | 0.753 | +0.021 (109/127) | +0.002 (68/127) | **0.50** [0.42, 0.59] (96) / 0.63 |
| ReXGradient-160K (pooled) | 108 | 0.726 | **0.771** | 0.761 | +0.027 (105/108) | 0.000 (52/108) | **0.74** [0.62, 0.87] (70) / 1.34 |
| &emsp;site `5TAQU` | 42 | 0.751 | **0.789** | 0.785 | +0.028 (42/42) | 0.000 (21/42) | **0.78** [0.64, 0.95] (38) / 0.83 |
| &emsp;site `UZOLC` | 26 | 0.746 | **0.788** | 0.803 | +0.026 (25/26) | 0.000 (13/26) | **0.73** [0.55, 0.88] (26) / 0.73 |
| &emsp;site `2FQ51` | 24 | 0.771 | **0.802** | 0.810 | +0.022 (23/24) | −0.001 (11/24) | **0.70** [0.53, 0.86] (23) / 0.70 |
| &emsp;site `DSL34` | 22 | 0.771 | **0.802** | 0.812 | +0.027 (22/22) | −0.001 (9/22) | **0.77** [0.62, 0.92] (18) / 0.82 |
| &emsp;site `IQYWW` | 21 | 0.750 | **0.792** | 0.808 | +0.026 (19/21) | −0.004 (7/21) | **0.57** [0.45, 0.68] (20) / 0.58 |
| &emsp;site `U8V2V` | 15 | 0.759 | **0.785** | 0.803 | +0.025 (15/15) | −0.002 (6/15) | **0.75** [0.60, 0.94] (15) / 0.75 |

- **Confound-inconsistent & natural AUROC gap shares:** CIFT recovers **0.71** of the target-trained reference's confound-inconsistent AUROC gain at Stanford and **0.74–0.89** across the six sites, while recovering essentially none of a natural-mix target model's natural-AUROC shift (`0.04` at Stanford; `−0.21` to `+0.14` at the sites, every 95% CI spanning 0).

## Dataset access

- **CheXpert Plus:** [stanfordaimi.azurewebsites.net](https://stanfordaimi.azurewebsites.net/) (requires Stanford AIMI DUA)
- **ReXGradient-160K:** [huggingface.co/datasets/rajpurkarlab/ReXGradient-160K](https://huggingface.co/datasets/rajpurkarlab/ReXGradient-160K)

Full transfer evaluation scripts are coming soon.
