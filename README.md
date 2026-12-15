<div align="center">

# Concept Invariance in Radiology Foundation Models through Representation Shaping

**Tristan Gallent<sup>1,\*</sup> · Ching Fang<sup>1,\*</sup>** · Maxwell Reynolds<sup>2</sup> · Jack Wessell<sup>2</sup> · Gian Marco Conte<sup>2</sup>

Matthew Kowal<sup>1</sup> · Jatin Nainani<sup>1</sup> · Fatih Dinc<sup>1</sup> · Neehar Kondapaneni<sup>1</sup> · Satchel Grant<sup>1</sup>
Ryo Yamamoto<sup>1</sup> · Matt Feiszli<sup>1</sup> · Chris Earls<sup>1</sup> · Andrew Lee<sup>1</sup> · Thomas Fel<sup>1</sup> · Thomas McGrath<sup>1</sup>
Owen Lewis<sup>1</sup> · Archa Jain<sup>1</sup> · Vera Sorin<sup>2</sup> · Matt Redlon<sup>2</sup>

**Panos Korfiatis<sup>2,†</sup> · Nicholas K. Wang<sup>1,†</sup>**

<sub><sup>1</sup>Goodfire &nbsp;·&nbsp; <sup>2</sup>Mayo Clinic &nbsp;·&nbsp; <sup>\*</sup>Equal contribution &nbsp;·&nbsp; <sup>†</sup>Equal senior contribution</sub>

<sub>Companion mechanistic shaping library: [`goodfire-ai/reliance`](https://github.com/goodfire-ai/reliance)</sub>

<br/>

<img src="assets/goodfire_logo.png" height="36" alt="Goodfire"/> &nbsp;&nbsp;&nbsp;&nbsp; <img src="assets/mayo_clinic_logo.png" height="36" alt="Mayo Clinic"/>

</div>

---

<img src="assets/method_overview.png" width="100%" alt="Concept-invariant fine-tuning across frozen radiology encoders and vision-language report generators"/>

---

Foundation models are entering radiology as general-purpose image encoders and vision–language report generators, yet they inherit clinical confounds—such as treating a chest tube as evidence of pneumothorax rather than pleural air itself, or inventing comparisons to nonexistent prior exams. Rebalancing data requires scarce counterexamples, while erasing concepts from internal features discards shared anatomy and cannot target generative pathways. We introduce **Concept-Invariant Fine-Tuning (CIFT)**, which separates what a model *encodes* from what a prediction *relies on*: it locates a named clinical confound inside internal representations and penalizes how much a prediction readout depends on it. Across 222 naturally confounded chest X-ray classification tasks in MIMIC-CXR, CIFT raises subgroup-balanced AUROC in 214 while preserving median overall performance, outperforms concept-erasure and adversarial baselines, transfers unchanged across hospitals, and mitigates paired confounds jointly, with exploratory pre-training diagnostics predicting gains beforehand. Applied inside the language model of two clinical report generators (MAIRA-2 and the reasoning model CheXOne), CIFT curbs text- and prompt-driven confounds without blinding the model to clinical findings.

---

## Separating Encoding from Reliance

Inside a frozen encoder or a vision–language model, a confounding concept manifests as a unit direction `v` (or rank-$r$ orthonormal subspace `V`) along which internal activations $x_\theta(z)$ shift when the concept is present versus absent. CIFT leaves the shared encoder intact and fine-tunes only the decision pathway (a linear readout head, or LoRA adapters in the language model) under:

```
Objective:  L(θ) = L_task(θ) + λ P(θ; V)
Erasure:    P(θ; V) = 1/2 E[ ( g_θ(x_θ(z)) − g_θ(x_θ(z) − V Vᵀ x_θ(z)) )² ]
```

where $g_\theta$ is a scalar prediction readout—a classifier's logit margin, a report generator's log-odds of stating a finding versus its negation, or a reasoning model's comparison-word log-odds across chain-of-thought and report tokens. Because CIFT constrains *readout dependence* rather than deleting concepts from representations, a model can still recognize and report a chest tube without using it as standalone evidence of pneumothorax.

<img src="assets/baselines_comparison.png" width="100%" alt="CIFT compared against LEACE, INLP, adversarial training, RR-ClArC, and group-balanced retraining across 181 retained MIMIC-CXR pairs"/>

Median paired test changes across the 181 retained pairs; error bars are 95% pair-bootstrap confidence intervals. The dotted line shows group-balanced training.

---

## Code

```
cift/
    directions.py   confound directions & spans: stratified DoM, denoised DoM, DoM-SVD,
                    paired SVD, PLS, finding-orthogonalized variants, VLM counterfactual spans
    train.py        two-logit linear head, erasure & gradient-input penalties, ridge control
    select.py       end-to-end sweep, validation selection, and fresh-seed refit (single & multi-confound)
    baselines.py    benchmark baselines: LEACE, INLP, adversarial head (GRL), and RR-ClArC
    diagnostics.py  pre-training diagnostics (G, H, D), head readings, and the gain predictor / keep rule
    residual.py     VLM residual-stream hooks (ResidualErasure, ResidualReset) & penalties
    lagrangian.py   DualRate — sets λ from gradient norms against a target reliance level
    metrics.py      natural & balanced AUROC, worst-group & inconsistent accuracy, D, amplification
    attribution.py  TokenTap, centred Grad-CAM, FORGrad, tile scores, and ROAD faithfulness checks
```

### 1. Frozen-encoder classification & pre-training diagnostics

```python
from cift import measure_diagnostics, run_cift

# Optional: exploratory pre-training reliance diagnostics (G, H, D) before penalized training
diag = measure_diagnostics(X_train, task_train, confound_train,
                           X_val, task_val, confound_val,
                           groups=patient_train, val_groups=patient_val)

# Fit ten DoM directions, qualify on validation, sweep penalties, and refit at fresh seeds
result = run_cift(X_train, task_train, confound_train,
                  X_val, task_val, confound_val, groups=patient_train)

print(result.summary())
print(result.readings(X_val))                       # head weights along confound & task directions
result.evaluate(X_test, task_test, confound_test)   # natural / balanced AUROC, inconsistent acc, D
```

Both functions accept `construction=(X_pool, task_pool, confound_pool, patient_pool)` to separate direction construction from head training, and `directions=previous_result.directions` to reuse a fitted direction bundle and its standardizer. Diagnostics draws a separate balanced training sample for headroom from that pool. Pass `balanced_training=(X_balanced, task_balanced, confound_balanced)` to use an exact previously selected balanced sample, including when reusing directions.

Diagnostics follow the original reference protocol: `G` and `H` use separate validation-patient selection and measurement halves. `D` independently selects unpenalized heads on the full validation set, refits at seeds 3–5, and scores their mean margin on all validation rows. `D_per_seed` reports the distinct mean of per-seed dependence metrics. Ordinary result evaluation defaults to computing metrics per seed and then averaging; use `aggregate="ensemble"` to score mean predictions instead.

### 2. Joint multi-confound mitigation

```python
from cift import run_cift_multi

# confounds_train / confounds_val have shape (n, m) with m >= 2 binary confounds
result = run_cift_multi(X_train, task_train, confounds_train,
                        X_val, task_val, confounds_val, names=("effusion", "cardiac"))
result.evaluate(X_test, task_test, confounds_test, which="both")
```

`run_cift_multi` also accepts a separate `construction` pool and pre-fitted `directions` keyed by the names above (for example, `directions=previous_result.directions`). All bundles must share identical standardizer means and scales. Joint spans retain each independent direction even when component spans overlap.

### 3. Residual-stream CIFT in vision–language models

**MAIRA-2 style** — project a counterfactual DoM-SVD span out of selected LM blocks and set $\lambda$ with `DualRate`:

```python
from cift import (
    DualRate, ResidualErasure, calibrate_random_unit,
    counterfactual_dom_svd, relative_erasure_penalty,
)

# 0-based indices for outputs after blocks 12, 16, 20, 24 (of 32)
block_ids = (11, 15, 19, 23)
spans = {b: counterfactual_dom_svd(orig[b], swapped[b], group_ids=report_ids, rank=4)
         for b in block_ids}

unit = calibrate_random_unit(readout_fn, block_keys=block_ids, width=4096, rank=4)
dual = DualRate(target=1.0, lr=0.05, start=1e-3)

g_unedit = readout_fn(None)
with ResidualErasure(lm_blocks, spans, positions=after_tube_mask):
    g_edit = readout_fn(spans)
penalty = relative_erasure_penalty(g_unedit, g_edit, unit=unit)
lam = dual.step(task_loss, penalty, lora_params, optimizer, clip_norm=1.0)
```

**CheXOne style** — reset a prompt-contrast direction to its neutral-prompt mean and penalize excess comparison log-odds:

```python
from cift import (
    ResidualReset, logsumexp_token_logodds,
    onesided_reset_penalty, prompt_contrast_direction,
)

# Residual stream entering block 24 of 36 (0-based index 24)
v_hist, mu_neutral = prompt_contrast_direction(history_acts, neutral_acts)
with torch.no_grad(), ResidualReset(lm_blocks[24], v_hist, mu_neutral, start=prompt_len):
    g_reset = logsumexp_token_logodds(model(**inputs).logits, comparison_token_ids, start=prompt_len)

g_hist = logsumexp_token_logodds(model(**inputs).logits, comparison_token_ids, start=prompt_len)
penalty = onesided_reset_penalty(g_hist, g_reset)
```

For cached generation, explicitly distinguish the prompt pass from output-only decoding. This is required for one-token prompts, whose length alone cannot identify the pass:

```python
with ResidualReset(lm_blocks[24], v_hist, mu_neutral, start=prompt_len, decode=False) as reset:
    prefill = model(**prompt_inputs)
    reset.decode = True
    decoded = model(**decode_inputs)  # new output tokens and the prompt's cached states
```

### 4. Visual attribution & ROAD faithfulness

<img src="assets/visual_attributions.png" width="100%" alt="Zero-shot Grad-CAM attribution shifts under CIFT on CC0 NIH ChestX-ray14 radiographs across chest tube, Swan-Ganz catheter, and anatomical mirror pairs"/>

Zero-shot Grad-CAM attribution shifts of MIMIC-CXR-trained heads evaluated on CC0 Public Domain NIH ChestX-ray14 radiographs (provided by the NIH Clinical Center; Wang et al., CVPR 2017). Difference maps show CIFT minus unpenalized Grad-CAM attribution; the image legend's decreased/increased “reliance” denotes lower/higher attribution, and these qualitative maps do not estimate a pixel-level causal effect.

```python
from cift import attribution as A

readouts = {
    "erm": result.raw_readouts("erm", X_val),
    "cift": result.raw_readouts("cift", X_val),
    "confound": A.confound_readout(result, X_val),
}
with A.TokenTap(encoder.encoder.layer[-1]) as tap:
    feature = pool(encoder(pixels))
maps = {role: A.maps(feature, tap.leaf, r, prefix=1, grid=37) for role, r in readouts.items()}
change = maps["cift"]["gradcam"] - maps["erm"]["gradcam"]
```

---

## Install

```bash
git clone https://github.com/goodfire-ai/cift-radiology.git
cd cift-radiology && pip install -e ".[attribution,examples,dev]"
pytest -m "not slow"
```

The core library needs only NumPy and PyTorch (`pip install -e .`). The `attribution` extra adds ROAD and plotting dependencies; `examples` adds Transformers for the small randomly initialized ViT demo; `dev` adds the test dependencies.

Self-contained CPU demos (no dataset DUAs or pretrained downloads required):

```bash
python examples/synthetic.py                  # single-confound CIFT + G/H/D diagnostics
python examples/synthetic_multi_confound.py   # joint two-confound span penalization
python examples/residual_vlm.py               # MAIRA-2 & CheXOne residual-stream CIFT in a tiny LM
python examples/attribution_vit.py --demo     # ViT Grad-CAM, FORGrad, and ROAD check
```

---

## Experiments

<img src="assets/vlm_results.png" width="100%" alt="MAIRA-2 pathway decomposition and CheXOne prompt-driven invented prior suppression"/>

MAIRA-2 shows base-model pathway effects and changes after CIFT; CIFT reports are pooled over ten seeds. Values are transformed log-odds effects, not probabilities, and overlapping pathways cannot be added. CheXOne bars average four seeds on 1,018 reporting-half films; error bars are 95% patient-bootstrap intervals.

| Setting | Model / Dataset | Result | Details |
|---|---|---|---|
| **Single-confound classifiers** | Frozen RAD-DINO on MIMIC-CXR (222 pairs; 181 retained) | **+0.029** median bal. AUROC (179/181), **+10.5 pts** incons. acc. (180/181), **+0.003** median nat. AUROC; exploratory gain predictor $\rho = 0.76$; adds **+0.008** atop tuned ridge | [`experiments/rad_dino/`](experiments/rad_dino/) ([`pairs.csv`](experiments/rad_dino/pairs.csv)) |
| **Cross-hospital transfer** | Unchanged MIMIC-CXR heads on CheXpert Plus (127 pairs) & ReXGradient-160K (108 pairs) | **+0.021** / **+0.027** bal. AUROC; closes **50%** (Stanford) and **57–78%** (6 ReXGradient sites) of balanced-target gap | [`experiments/transfer/`](experiments/transfer/) |
| **Paired confounds** | Frozen RAD-DINO on 19 two-confound MIMIC-CXR tasks | Joint span **+0.021** bal. AUROC (19/19), **+11.1 pts** all-incons. acc. (19/19) vs. +0.013 / +0.011 single-confound | [`experiments/multi_confound/`](experiments/multi_confound/) |
| **Report generator (text pathway)** | MAIRA-2 (Rad-DINO + Vicuna-7B), pneumothorax $\times$ chest tube | Tube-only FPs **−6.0 pts**, incons. acc. **+5.2 pts** vs. random-span control; forced-opening calls **50% → 37%**; tube-text path **+0.52 → −0.11** | [`experiments/maira2/`](experiments/maira2/) |
| **Reasoning VLM (prompt pathway)** | CheXOne (Qwen2.5-VL-3B) during continued GRPO, invented prior comparisons | Prompt-triggered hallucinations **20.4% → 0.3%** (report) and **52.0% → 17.6%** (reasoning); **−12.7 pts** on withheld comparison phrasings vs. keyword push-down | [`experiments/chexone/`](experiments/chexone/) |

Clinical datasets (MIMIC-CXR, Chest ImaGenome, CheXpert Plus, ReXGradient-160K) require data use agreements and are not distributed in this repository; each experiment README documents exact protocols, controls, and dataset access links.

---

## Citation

```bibtex
@article{gallent2026cift,
  title   = {Concept Invariance in Radiology Foundation Models through Representation Shaping},
  author  = {Gallent, Tristan and Fang, Ching and Reynolds, Maxwell and Wessell, Jack and Conte, Gian Marco and
             Kowal, Matthew and Nainani, Jatin and Dinc, Fatih and Kondapaneni, Neehar and Grant, Satchel and
             Yamamoto, Ryo and Feiszli, Matt and Earls, Chris and Lee, Andrew and Fel, Thomas and
             McGrath, Thomas and Lewis, Owen and Jain, Archa and Sorin, Vera and Redlon, Matt and
             Korfiatis, Panos and Wang, Nicholas K.},
  journal = {bioRxiv},
  year    = {2026},
}
```

For the companion framework on mechanistic shaping and monitoring across vision, language, and RL:

```bibtex
@article{fel2026shaping,
  title   = {Shaping \& Monitoring Models through their Internal Representations},
  author  = {Fel, Thomas and Kowal, Matthew and Feiszli, Matt and Grant, Satchel and Lee, Andrew and Earls, Chris and
             Dinc, Fatih and Shyam, Vasudev and Bhalla, Usha and Bergen, Leon and Boppana, Siddharth and Fang, Ching and
             Byun, Michael and Gallent, Tristan and Wang, Nicholas and Haklay, Tal and Hazra, Dron and
             Kondapaneni, Neehar and Watts, Connor and Panwar, Ryan and Dooms, Thomas and
             Merullo, Jack and Geiger, Atticus and Lubana, Ekdeep Singh and
             McGrath, Thomas and Lewis, Owen},
  journal = {arXiv preprint arXiv:2611.07071},
  year    = {2026},
}
```
