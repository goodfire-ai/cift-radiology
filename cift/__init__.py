"""CIFT: concept-invariant fine-tuning across frozen encoders and vision-language models.

Separating what a model encodes from what a prediction relies on:

    directions.py   estimate confound directions/spans: stratified DoM, denoised DoM, DoM-SVD,
                    paired SVD, PLS, orthogonalized variants, and VLM counterfactual directions
    train.py        linear head with erasure and gradient-input reliance penalties (+ ridge control)
    select.py       end-to-end validation sweep and refit for single (`run_cift`) and multiple confounds
    baselines.py    benchmark baselines: LEACE, INLP, adversarial head (GRL), and RR-ClArC
    diagnostics.py  pre-training reliance diagnostics (G, H, D), head readings, and the gain predictor
    residual.py     VLM residual-stream CIFT hooks (`ResidualErasure`, `ResidualReset`) and penalties
    lagrangian.py   `DualRate` -- gradient-norm-scaled dual ascent on lambda without a sweep
    metrics.py      natural/balanced AUROC, group accuracies, confound dependence D, and amplification
    attribution.py  centred Grad-CAM, FORGrad, tile scores, and ROAD faithfulness checks
"""
from .baselines import (
    AdversarialHead,
    apply_inlp,
    apply_leace,
    fit_adversarial,
    fit_inlp,
    fit_leace,
    fit_logistic,
    fit_rrclarc,
    ledoit_wolf_covariance,
    rrclarc_penalty,
    signal_cav,
)
from .diagnostics import GainPredictor, erasable_gap, head_reading, headroom, measure_diagnostics
from .directions import (
    Directions,
    InsufficientData,
    balanced_construction,
    balanced_construction_multi,
    counterfactual_dom_svd,
    fit_directions,
    joint_span,
    prompt_contrast_direction,
    qualify,
)
from .lagrangian import DualRate
from .metrics import amplification, association_sign, confound_dependence, evaluate, evaluate_multi, rank_auc
from .residual import (
    ResidualErasure,
    ResidualReset,
    calibrate_random_unit,
    contrast_logodds,
    logsumexp_token_logodds,
    onesided_reset_penalty,
    random_orthonormal_basis,
    relative_erasure_penalty,
    sequence_comparison_prob,
)
from .select import CIFTResult, Config, MultiCIFTResult, run_cift, run_cift_multi
from .train import Head, erase_penalty, fit, gradinput_penalty, gradinput_share, project_out, ridge_penalty

__all__ = [
    'AdversarialHead', 'CIFTResult', 'Config', 'Directions', 'DualRate', 'GainPredictor', 'Head',
    'InsufficientData', 'MultiCIFTResult', 'ResidualErasure', 'ResidualReset', 'amplification',
    'apply_inlp', 'apply_leace', 'association_sign', 'balanced_construction',
    'balanced_construction_multi', 'calibrate_random_unit', 'confound_dependence', 'contrast_logodds',
    'counterfactual_dom_svd', 'erasable_gap', 'erase_penalty', 'evaluate', 'evaluate_multi', 'fit',
    'fit_adversarial', 'fit_directions', 'fit_inlp', 'fit_leace', 'fit_logistic', 'fit_rrclarc',
    'gradinput_penalty', 'gradinput_share', 'head_reading', 'headroom', 'joint_span',
    'ledoit_wolf_covariance', 'logsumexp_token_logodds', 'measure_diagnostics',
    'onesided_reset_penalty', 'project_out', 'prompt_contrast_direction', 'qualify',
    'random_orthonormal_basis', 'rank_auc', 'relative_erasure_penalty', 'ridge_penalty',
    'rrclarc_penalty', 'run_cift', 'run_cift_multi', 'sequence_comparison_prob', 'signal_cav',
]
