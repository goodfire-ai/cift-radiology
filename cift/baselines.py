"""Deconfounding baselines benchmarked against CIFT in the paper (Methods, "Baselines").

All four baselines are implemented self-contained in NumPy and PyTorch with exact parity to the
paper's protocols:

  - **LEACE** (`fit_leace`, `apply_leace`): closed-form linear concept erasure (Belrose et al., 2023)
    with Ledoit-Wolf covariance shrinkage (Ledoit & Wolf, 2004), fitted on the balanced construction
    sample so the eraser targets the confound rather than correlated task signal.
  - **INLP** (`fit_inlp`, `apply_inlp`): iterative nullspace projection (Ravfogel et al., 2020),
    repeatedly fitting a class-balanced L2-regularized logistic probe on the construction sample and
    projecting out its normal (1, 4, or 16 rounds in the paper).
  - **Adversarial head** (`AdversarialHead`, `fit_adversarial`): identity-initialized linear adapter
    under a two-logit head trained against a task-conditioned 256-unit MLP confound adversary via a
    gradient-reversal layer (Ganin & Lempitsky, 2015; strength 0.1, 0.3, 1, or 3).
  - **RR-ClArC** (`signal_cav`, `rrclarc_penalty`, `fit_rrclarc`): latent-gradient penalty along the
    unstratified natural-sample signal CAV h (Dreyer et al., 2024; lambda 0.01 to 3,000).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .directions import InsufficientData, unit
from .metrics import rank_auc
from .train import (
    BATCH,
    BETAS,
    EPOCHS,
    EPS,
    PENALTY_FACTOR,
    WARMUP,
    WARMUP_FACTOR,
    WEIGHT_DECAY,
    Head,
    readout,
    seed_everything,
)

ADVERSARY_HIDDEN = 256


# ------------------------------------------------------------------ Ledoit-Wolf & LEACE

def ledoit_wolf_covariance(X):
    """Analytical Ledoit-Wolf (2004) shrunk sample covariance toward (tr(S)/d) I.

    Returns (sigma, shrinkage) matching `sklearn.covariance.ledoit_wolf` to machine precision.
    """
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    Xc = X - X.mean(0, keepdims=True)
    S = (Xc.T @ Xc) / n
    mu = float(np.trace(S) / d)
    delta2 = float(np.sum((S - mu * np.eye(d)) ** 2))
    if delta2 == 0:
        return S, 0.0
    norms2 = np.sum(Xc * Xc, axis=1)
    beta2 = float((np.sum(norms2 ** 2) / (n * n)) - (np.sum(S * S) / n))
    shrink = float(np.clip(beta2 / delta2, 0.0, 1.0))
    return (1.0 - shrink) * S + shrink * mu * np.eye(d), shrink


def fit_leace(Z, confound, shrinkage=True):
    """Fit LEACE (Belrose et al., 2023) for one binary concept on standardized features `Z` (n, d).

    Moves each row along d = Cov(Z, c) by (d . Sigma^-1 (z - mu)) / (d . Sigma^-1 d), making
    Cov(apply_leace(Z), c) == 0 on the fitting rows. Returns `(eraser_dict, info_dict)`.
    """
    Z = np.asarray(Z, dtype=np.float64)
    c = np.asarray(confound, dtype=np.float64)
    if len(np.unique(c)) != 2:
        raise InsufficientData('LEACE requires both concept values')
    mean = Z.mean(0)
    d = ((Z - mean) * (c - c.mean())[:, None]).mean(0)
    if shrinkage:
        sigma, amount = ledoit_wolf_covariance(Z)
    else:
        sigma, amount = np.atleast_2d(np.cov(Z, rowvar=False, bias=True)), 0.0
    w = np.linalg.solve(sigma, d)
    denom = float(d @ w)
    if not denom > 0:
        raise InsufficientData('degenerate LEACE cross-covariance')
    eraser = {'mean': mean, 'direction': d, 'probe': w / denom}
    info = {'shrinkage': float(amount), 'rows': len(Z)}
    return eraser, info


def apply_leace(Z, eraser):
    """Apply a fitted LEACE eraser to NumPy arrays or PyTorch tensors."""
    if torch.is_tensor(Z):
        mean = torch.as_tensor(eraser['mean'], device=Z.device, dtype=Z.dtype)
        probe = torch.as_tensor(eraser['probe'], device=Z.device, dtype=Z.dtype)
        direction = torch.as_tensor(eraser['direction'], device=Z.device, dtype=Z.dtype)
        return Z - ((Z - mean) @ probe)[:, None] * direction
    Z = np.asarray(Z, dtype=np.float64)
    return Z - ((Z - eraser['mean']) @ eraser['probe'])[:, None] * eraser['direction']


# ------------------------------------------------------------------ INLP

def fit_logistic(X, y, l2=1e-3, max_iter=300):
    """Class-balanced L2-regularized binary logistic regression via LBFGS (unpenalized intercept)."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(np.unique(y)) != 2:
        raise InsufficientData('logistic fit requires both classes')
    x = torch.as_tensor(X, dtype=torch.float64)
    target = torch.as_tensor(y, dtype=torch.float64)
    n, d = x.shape
    weights = torch.where(target > 0.5, n / (2.0 * target.sum()), n / (2.0 * (n - target.sum())))
    theta = torch.zeros(d + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        logits = x @ theta[:-1] + theta[-1]
        loss = (weights * F.binary_cross_entropy_with_logits(logits, target, reduction='none')).mean()
        loss = loss + 0.5 * l2 * theta[:-1].square().sum()
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(theta.grad).all():
            raise ValueError('nonfinite logistic optimization')
        return loss

    opt.step(closure)
    result = theta.detach().numpy().copy()
    return result[:-1], float(result[-1])


def fit_inlp(Z, confound, rounds=16, l2=1e-3, max_iter=300):
    """Iterative Nullspace Projection (Ravfogel et al., 2020): fit logistic probe, project out, repeat.

    Returns orthonormal `(k, d)` basis (`k <= rounds`) in round order so `basis[:r]` is the r-round
    projection basis (r in {1, 4, 16} in the paper).
    """
    Z = np.asarray(Z, dtype=np.float64)
    c = np.asarray(confound, dtype=np.float64)
    basis, rest = [], Z.copy()
    for _ in range(rounds):
        w, _ = fit_logistic(rest, c, l2=l2, max_iter=max_iter)
        for b in basis:
            w = w - (w @ b) * b
        try:
            w = unit(w)
        except InsufficientData:
            break
        basis.append(w)
        rest = rest - (rest @ w)[:, None] * w
    if not basis:
        raise InsufficientData('INLP found no non-degenerate direction')
    return np.vstack(basis)


def apply_inlp(Z, basis, rounds=None):
    """Project out the first `rounds` INLP directions from NumPy arrays or PyTorch tensors."""
    B = basis if rounds is None else basis[:rounds]
    if torch.is_tensor(Z):
        bt = torch.as_tensor(B, device=Z.device, dtype=Z.dtype)
        return Z - (Z @ bt.T) @ bt
    Z = np.asarray(Z, dtype=np.float64)
    return Z - (Z @ B.T) @ B


# ------------------------------------------------------------------ Adversarial head (GRL)

class _GradReverse(torch.autograd.Function):
    """Identity forward; scales incoming backward gradient by -scale."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = float(scale)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.scale * grad, None


class AdversarialHead(Head):
    """Identity-initialized linear adapter under a two-logit head with a task-conditioned MLP adversary.

    At deployment only `linear(adapter(x))` is used, keeping the deployed decision function in the
    same linear model class as ERM and CIFT. During training, a 1-hidden-layer MLP (256 units) reads
    `[adapter(x), task_label]` through a gradient-reversal layer of strength `lam` to predict the
    confound, encouraging the adapter to remove confound information beyond what the task explains.
    """

    def __init__(self, width, hidden=ADVERSARY_HIDDEN):
        super().__init__(width)
        self.adapter = nn.Linear(width, width)
        with torch.no_grad():
            self.adapter.weight.copy_(torch.eye(width))
            self.adapter.bias.zero_()
        self.adversary = nn.Sequential(nn.Linear(width + 1, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def logits(self, x):
        return self.linear(self.adapter(x))

    def margin_weights(self):
        """Effective linear margin weights (w, b) on standardized x: forward(x) == x @ w + b."""
        w_head, b_head = super().margin_weights()
        A = self.adapter.weight.detach()
        b_a = self.adapter.bias.detach()
        return A.T @ w_head, b_head + b_a @ w_head

    def confound_logits(self, x, y, scale):
        h = _GradReverse.apply(self.adapter(x), float(scale))
        return self.adversary(torch.cat([h, y.to(h.dtype)[:, None]], dim=-1))


def fit_adversarial(x, y, confound, validation, lam=1.0, lr=1e-3, seed=0, epochs=EPOCHS,
                    batch=BATCH, hidden=ADVERSARY_HIDDEN, ridge=0.0):
    """Train an `AdversarialHead` with gradient-reversal strength `lam`, selecting best val AUROC epoch."""
    if lam <= 0:
        raise ValueError('adversarial gradient-reversal strength lam must be positive')
    if epochs <= WARMUP:
        raise ValueError('epochs must exceed the warmup')
    vx, vy = validation
    c = torch.as_tensor(confound, device=x.device, dtype=torch.int64)
    seed_everything(seed)
    head = AdversarialHead(x.shape[1], hidden=hidden).to(x.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=WARMUP_FACTOR, total_iters=WARMUP),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs - WARMUP)], milestones=[WARMUP])
    generator = torch.Generator(device=x.device).manual_seed(seed)
    labels = vy.cpu().numpy()
    best, state, history = None, None, []
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(x), device=x.device, generator=generator)
        for i in range(0, len(x), batch):
            ix = order[i:i + batch]
            loss = F.cross_entropy(head.logits(x[ix]), y[ix])
            loss = loss + F.cross_entropy(head.confound_logits(x[ix], y[ix], lam), c[ix])
            if ridge > 0:
                loss = loss + PENALTY_FACTOR * ridge * head.linear.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        margins = readout(head, vx)
        row = dict(epoch=epoch, val_auroc=rank_auc(labels, margins),
                   val_accuracy=float(((margins > 0) == labels).mean()))
        history.append(row)
        key = (row['val_auroc'], row['val_accuracy'], -epoch)
        if best is None or key > best:
            best, state = key, {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    return head, history


# ------------------------------------------------------------------ RR-ClArC (Dreyer et al., 2024)

def signal_cav(x, confound):
    """Unstratified unit covariance vector h = normalize(Cov(x, c)) on the natural training sample."""
    is_tensor = torch.is_tensor(x)
    if is_tensor:
        c = torch.as_tensor(confound, device=x.device, dtype=x.dtype)
        h = ((x - x.mean(0)) * (c - c.mean())[:, None]).sum(0)
        norm = h.norm()
        if not torch.isfinite(norm) or float(norm) <= 1e-12:
            raise InsufficientData('degenerate signal CAV')
        return (h / norm)[None]
    X = np.asarray(x, dtype=np.float64)
    c = np.asarray(confound, dtype=np.float64)
    h = ((X - X.mean(0)) * (c - c.mean())[:, None]).sum(0)
    return unit(h)[None]


def rrclarc_penalty(logits, x, h, signs):
    """RR-ClArC penalty: E[(grad_x (signs . logits) . h)^2] for random m in {-1, +1}^2 per row."""
    basis = h[None] if h.ndim == 1 else h
    (g,) = torch.autograd.grad((signs * logits).sum(), x, create_graph=True)
    return (g @ basis.T).square().sum(-1).mean()


def fit_rrclarc(x, y, h, validation, lam=1.0, lr=1e-3, seed=0, epochs=EPOCHS, batch=BATCH, ridge=0.0):
    """Train a linear head with the RR-ClArC random-logit gradient penalty along unit signal CAV `h`."""
    if lam <= 0:
        raise ValueError('rrclarc takes a positive strength lam')
    if epochs <= WARMUP:
        raise ValueError('epochs must exceed the warmup')
    vx, vy = validation
    V = torch.as_tensor(h, device=x.device, dtype=torch.float32)
    V = V[None] if V.ndim == 1 else V
    if not torch.allclose(V @ V.T, torch.eye(len(V), device=V.device), atol=1e-5):
        raise ValueError('h rows must be orthonormal')
    seed_everything(seed)
    head = Head(x.shape[1]).to(x.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=WARMUP_FACTOR, total_iters=WARMUP),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs - WARMUP)], milestones=[WARMUP])
    generator = torch.Generator(device=x.device).manual_seed(seed)
    labels = vy.cpu().numpy()
    best, state, history = None, None, []
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(x), device=x.device, generator=generator)
        for i in range(0, len(x), batch):
            ix = order[i:i + batch]
            seen = x[ix].detach().requires_grad_(True)
            logits = head.logits(seen)
            signs = torch.randint(0, 2, logits.shape, device=x.device, generator=generator).mul(2).sub(1)
            pen = rrclarc_penalty(logits, seen, V, signs.to(logits.dtype))
            loss = F.cross_entropy(logits, y[ix]) + PENALTY_FACTOR * float(lam) * pen
            if ridge > 0:
                loss = loss + PENALTY_FACTOR * ridge * head.linear.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        margins = readout(head, vx)
        row = dict(epoch=epoch, val_auroc=rank_auc(labels, margins),
                   val_accuracy=float(((margins > 0) == labels).mean()))
        history.append(row)
        key = (row['val_auroc'], row['val_accuracy'], -epoch)
        if best is None or key > best:
            best, state = key, {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    return head, history
