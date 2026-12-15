# Curbing prompt-driven invented prior comparisons in CheXOne

This experiment applies CIFT during reinforcement-learning post-training (continued GRPO) of the reasoning-enabled radiology report generator [CheXOne](https://arxiv.org/abs/2604.00493) (Qwen2.5-VL-3B, 36 language layers) to suppress hallucinated comparisons to nonexistent prior exams when only a single radiograph is shown.

## Confounded hallucinations & Stage1 GRPO control

- **Baseline rates (6,081 reporting-half single films, default prompt):** Final CheXOne invents prior comparisons (*"unchanged"*, *"stable"*, *"remains"*, *"compared with prior"*) in **60.5%** of reports and **94.9%** of reasoning traces (up from 22.8% / 26.3% at Stage1 SFT). Without any prompt indication (5,046 films with known status), it invents comparisons on **81.7%** of follow-up studies vs. **39.0%** of studies with no documented prior (a **+42.7 pp** gap, up from **+20.8 pp** at Stage1). Adding a prior-implying prompt indication raises hallucinations from **62.2% $\to$ 80.0%** in reports and **93.3% $\to$ 99.4%** in reasoning.
- **Stage1 GRPO control:** Running continued GRPO from Stage1 with CheXOne's reward lowered the follow-up gap to **+7.3 pp** (single films) and **+16.8 pp** (mixed with progression pairs), attributing the amplification to CheXOne's overall post-training rather than GRPO alone.

## Finding and validating the history direction (`cift.directions`, `cift.residual`)

- **Estimating $v_{\mathrm{hist}}$ (`cift.prompt_contrast_direction`):** Estimated in the offline paired-loss model on 1,000 selection-half films (500 MIMIC-CXR, 500 ReXGradient), teacher-forcing each film's fixed output under a history vs. neutral training indication. Averaging residual states entering **block 24 of 36** (chosen post hoc after no layer cleared the 0.90 separation bar; split-half cos 0.999, separation 0.812) over output tokens gives unit $v_{\mathrm{hist}}$ and neutral-prompt baseline coordinate $\bar{c}_0$.
- **Pre-declared replication checks (c1–c4, `cift.ResidualReset`):** On 600 fresh selection-half films under held-out evaluation indications, all four replication checks pass: resetting output-token coordinates along $v_{\mathrm{hist}}$ to $\bar{c}_0$ lowers the teacher-forced comparison-propensity proxy ($1 - \prod_t(1-p_t)$) from 22.4% $\to$ 3.5% in reports (closing **87%** of the gap to neutral 0.7%) and 28.6% $\to$ 15.7% in reasoning (closing **50%** of the gap to 2.9%), while matched random resets leave both unchanged (22.3% / 27.5%), amplification raises them (26.4% / 46.0%), and unrelated token log-probabilities move by only −0.012 nats/token. In free generation (160 films), resetting $v_{\mathrm{hist}}$ cuts invented comparisons by **29 pts** in reports (30.6% $\to$ 1.9%) and **22 pts** in reasoning (70.0% $\to$ 47.5%) while keeping unrelated findings and devices within 1 point (0.6 pts).

## Training recipe (GRPO + paired loss + CIFT)

- **Base objective:** Continued GRPO from final CheXOne (format + $2 - 2\sigma(\mathrm{RadCliQ})$ reward, 8 films $\times$ 8 rollouts/step, LoRA $r = 16, \alpha = 32$, dropout 0.05 on all LM attention & MLP projections, vision encoder frozen, AdamW $\text{lr} = 10^{-5}$, 20-step warm-up, 1,000-step cosine stopped at step 300, 4 seeds; GRPO alone uses $\beta = 0.001$ and 2 seeds, while paired-loss and CIFT arms are fully matched at $\beta = 0.02$ and 4 seeds).
- **Paired loss:** On 4 MIMIC-CXR progression pairs/step, pushes comparison-word log-odds $g$ (`cift.logsumexp_token_logodds`) down on single-film inputs ($\mathrm{softplus}(g - \mathrm{logit}\,0.05)$) while holding $g$ near CheXOne's value when the prior film is also shown; weighted by `cift.DualRate` toward a 5% single-film comparison target.
- **CIFT term (`cift.onesided_reset_penalty`):** On the history-prompted single-image item, adds $\sum_{\mathrm{ch} \in \{\text{report}, \text{reasoning}\}} \mathrm{relu}(g_{\mathrm{ch}} - \mathrm{sg}(\tilde{g}_{\mathrm{ch}}))^2$, where $\tilde{g}_{\mathrm{ch}}$ resets $v_{\mathrm{hist}}$ at block 24 to $\bar{c}_0$; weighted at step 0 to half the paired-loss gradient norm.

## Results (reporting half, 4 seeds)

Invented comparison rates (%) under held-out evaluation indications (1,018 films) and finding-matched indications (e.g. `"Pleural effusion."` vs. `"Pleural effusion, follow-up."`):

| Model | Indications | Report (neutral $\to$ history, gap) | Reasoning (neutral $\to$ history, gap) |
|---|---|---:|---:|
| Final CheXOne | Evaluation | 62.2 $\to$ 80.0 (+17.8) | 93.3 $\to$ 99.4 (+6.1) |
| GRPO + paired loss | Evaluation | 0.7 $\to$ 20.4 (+19.7) | 8.1 $\to$ 52.0 (+43.9) |
| **GRPO + paired loss + CIFT** | **Evaluation** | **0.3 $\to$ 0.3 (+0.0)** | **6.0 $\to$ 17.6 (+11.6)** |
| Final CheXOne | Finding-matched | 67.4 $\to$ 73.8 (+6.4) | 86.5 $\to$ 98.4 (+11.9) |
| GRPO + paired loss | Finding-matched | 1.4 $\to$ 13.9 (+12.5) | 9.0 $\to$ 46.1 (+37.2) |
| **GRPO + paired loss + CIFT** | **Finding-matched** | **0.3 $\to$ 0.6 (+0.3)** | **5.6 $\to$ 15.5 (+9.9)** |

- **Output-level push-down control (full word list vs. word split):** With the full word list, a matched output-level push-down ($\mathrm{softplus}(g - \mathrm{logit}\,0.05)$ on the history item) also closed the report prompt gap (+0.0), left a slightly smaller reasoning gap (+9.7 vs. +11.6), and left similar rewording (blind Qwen3-32B judge diff `−0.8 [−2.3, +0.7]` pts). When explicit prior references (`compared`, `comparison`, `compare`) are held out of training (word split, fresh seeds 4–11), CIFT leaves **12.7 pp fewer** unseen explicit references under evaluation history prompts (`34.3%` vs. `47.0%`, permutation $p = 0.007$) and **11.5 pp fewer** on default-prompt MIMIC-CXR follow-ups (`22.8%` vs. `34.3%`, $p = 0.0001$). At matched suppression of trained words, CIFT's lead holds on the default prompt (`−8.0 [−11.3, −5.1]` pts) and is `−6.5 [−13.9, +2.3]` pts under evaluation history prompts.
- **Report quality & off-target churn (6,081 reporting-half films):** Automated RadCliQ and CheXbert finding F1 change modestly with overlapping 95% CIs across recipes; finding churn relative to CheXOne (dropped / added definite-positive findings) is 22.9% / 8.9% for CIFT, 21.1% / 8.1% for paired loss, and 13.1% / 7.4% for GRPO alone. Compared with the output push-down (exploratory), CIFT had smaller lung-opacity F1 drop (`−0.032` vs. `−0.047`) and did not lengthen reports (`−1.5` vs. `+5.1` words).

See [`examples/residual_vlm.py`](../../examples/residual_vlm.py) for a self-contained CPU demo of `prompt_contrast_direction` + `ResidualReset` + `onesided_reset_penalty`. Full CheXOne training scripts require MIMIC-CXR and ReXGradient-160K access and are coming soon. See [MIMIC-CXR access](../rad_dino/README.md#dataset-access) and [ReXGradient-160K access](../transfer/README.md#dataset-access).
