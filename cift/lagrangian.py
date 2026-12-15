"""Gradient-norm-scaled dual ascent for setting the penalty weight lambda without a sweep.

At a stationary point of L + lambda P the gradients balance, so lambda ~ ||grad L|| / ||grad P||:
an exchange rate between two quantities in different units rather than a free hyperparameter.
`DualRate` tracks an exponential moving average of that ratio and ascends a dimensionless multiplier
kappa against a constraint P <= target (where P is normalized into random-subspace units so target = 1
means relying on the confound span no more than on a random span, as in MAIRA-2).

Supports both single-batch updates (`step`) and micro-batch gradient accumulation (`combine`, as used
when fine-tuning large vision-language models with LoRA).
"""
import math

import torch


def softplus(u):
    """log(1 + e^u), without overflowing for large u."""
    if u > 30.0:
        return float(u)
    return math.log1p(math.exp(u))


def inverse_softplus(x):
    """The u with softplus(u) = x."""
    if x <= 0.0:
        raise ValueError('inverse_softplus requires x > 0')
    if x > 30.0:
        return float(x)
    return math.log(math.expm1(x))


def gradient_norm(grads):
    """Global L2 norm ||g|| over a parameter gradient list at once."""
    sq = sum(g.detach().float().pow(2).sum() for g in grads if g is not None)
    if not torch.is_tensor(sq):
        return torch.tensor(0.0)
    return torch.sqrt(sq)


class DualRate:
    """lambda = kappa * ||grad L|| / ||grad P||, with kappa ascended on log(P / target).

    Parameters
    ----------
    target : float
        Desired upper bound on the penalty value (1.0 when P is normalized by a random subspace).
    lr : float
        Dual ascent step size on the unconstrained accumulator u (kappa = softplus(u)).
    start : float
        Initial value of kappa.
    ema : float
        Exponential moving average smoothing factor for both the gradient-norm ratio and P.
    cap : float
        Safety upper bound on kappa and lambda.
    floor : float | None
        Optional lower bound on kappa so a constraint satisfied for many steps stays responsive
        if violated later (used in CheXOne's paired-loss dual).
    """

    def __init__(self, target=1.0, lr=0.05, start=1e-3, ema=0.9, cap=1e6, floor=None):
        if target <= 0:
            raise ValueError('target must be positive')
        self.target, self.lr, self.ema, self.cap = float(target), float(lr), float(ema), float(cap)
        self.floor = None if floor is None else float(floor)
        self.u = inverse_softplus(start)
        self.ratio, self.value = None, None
        self.history = []

    @property
    def kappa(self):
        """Dimensionless multiplier remaining once units are read off the gradients."""
        return min(softplus(self.u), self.cap)

    @property
    def lam(self):
        return self.history[-1][0] if self.history else 0.0

    def combine(self, params, task_grads, pen_grads, pen_value):
        """Set param.grad = task_grad + lambda * pen_grad for accumulated gradients, then ascend kappa.

        Returns the applied scalar lambda. Does not call `opt.step()`, so callers may apply gradient
        clipping, distributed all-reduce, or custom scheduler logic before stepping.
        """
        t_norm = gradient_norm(task_grads)
        p_norm = gradient_norm(pen_grads).clamp(min=1e-12)
        seen = float(t_norm / p_norm)
        self.ratio = seen if self.ratio is None else self.ema * self.ratio + (1.0 - self.ema) * seen
        lam = min(self.kappa * self.ratio, self.cap)

        for param, on_l, on_p in zip(params, task_grads, pen_grads):
            first = torch.zeros_like(param) if on_l is None else on_l
            second = torch.zeros_like(param) if on_p is None else on_p
            param.grad = first + lam * second

        found = float(pen_value)
        self.value = found if self.value is None else self.ema * self.value + (1.0 - self.ema) * found
        u_next = self.u + self.lr * math.log(max(self.value, 1e-12) / self.target)
        u_next = min(u_next, inverse_softplus(self.cap))
        if self.floor is not None:
            u_next = max(u_next, inverse_softplus(self.floor))
        self.u = u_next
        self.history.append((lam, self.kappa, self.value))
        return lam

    def step(self, task, penalty, params, opt, clip_norm=None):
        """Compute task and penalty gradients, combine them with lambda, step `opt`, and ascend kappa."""
        params = list(params)
        on_task = torch.autograd.grad(task, params, retain_graph=True, allow_unused=True)
        on_penalty = torch.autograd.grad(penalty, params, allow_unused=True)
        lam = self.combine(params, on_task, on_penalty, float(penalty.detach()))
        if clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, clip_norm)
        opt.step()
        return lam

    def satisfied(self, tolerance=0.1):
        """Whether the smoothed penalty value is within `tolerance` of `target`."""
        return self.value is not None and self.value <= self.target * (1.0 + tolerance)
