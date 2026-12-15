"""A two-logit linear head on frozen features, trained with or without a confound reliance penalty.

    loss = cross_entropy(head(x), y) + 0.5 * lam * penalty(head, x, V) [+ 0.5 * ridge * ||W||^2]

`V` is an orthonormal (k, d) basis from `cift.directions`, in the same standardized coordinates as
`x`. Two reliance penalties:

    erase      E[(g(x) - g(x with span(V) projected out))^2]: what the margin loses when the
               confound subspace is removed. For a linear head g(x) = <w, x> + b and unit v,
               this reduces to the closed-form ridge on w along v: <w, v>^2 E[<x, v>^2].
    gradinput  E[share^2] * sqrt(d), where share = (dg.V)(x.V) / |dg * x|^(beta): the first-order
               part of the margin that flows through V, relative to the input's total contribution.

Passing `ridge > 0` adds an isotropic L2 penalty on the head weights (the paper's ridge and
ridge + CIFT controls).
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import rank_auc

BATCH, WEIGHT_DECAY, BETAS, EPS = 64, 0.01, (0.9, 0.999), 1e-8
EPOCHS, WARMUP, WARMUP_FACTOR = 200, 2, 0.1
PENALTY_FACTOR, BETA, FLOOR = 0.5, 0.5, 1e-3
METHODS = ('erm', 'erase', 'gradinput')


class Head(nn.Module):
    """Two logits on frozen features; the readout is their margin."""

    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, 2)

    def logits(self, x):
        return self.linear(x)

    def forward(self, x):
        z = self.logits(x)
        return z[..., 1] - z[..., 0]

    def margin_weights(self):
        """(w, b) with forward(x) == x @ w + b."""
        w, b = self.linear.weight, self.linear.bias
        return (w[1] - w[0]).detach(), (b[1] - b[0]).detach()


def project_out(x, V):
    """Remove the component of `x` in the span of orthonormal rows `V` ((d,) or (k, d))."""
    basis = V[None] if V.ndim == 1 else V
    return x - (x @ basis.T) @ basis


def erase_penalty(g, x, V):
    """Squared margin change under projection off span(V): E[(g(x) - g(x - P_V x))^2]."""
    return (g(x) - g(project_out(x, V))).square().mean()


def gradinput_share(g, x, V, beta=BETA, floor=FLOOR):
    """First-order contribution through each atom of V, over the input's total contribution. (n, k)."""
    basis = V[None] if V.ndim == 1 else V
    if not x.requires_grad:
        x = x.detach().requires_grad_(True)
    dg, = torch.autograd.grad(g(x).sum(), x, create_graph=True)
    found = (dg @ basis.T) * (x @ basis.T)
    total = (dg * x).pow(2).sum(-1, keepdim=True)
    return found / (total + floor * total.detach().mean()).pow(beta / 2)


def gradinput_penalty(g, x, V):
    return gradinput_share(g, x, V).square().mean() * x.shape[-1] ** 0.5


def ridge_penalty(head):
    """Isotropic L2 penalty on the linear head's weight matrix ||W||_F^2 (for ridge and ridge + CIFT controls)."""
    return head.linear.weight.square().sum()


PENALTIES = {'erase': erase_penalty, 'gradinput': gradinput_penalty}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def readout(head, x, batch=4096):
    head.eval()
    return torch.cat([head(x[i:i + batch]) for i in range(0, len(x), batch)]).cpu().numpy()


def fit(x, y, validation, V=None, method='erm', lam=0.0, lr=1e-3, seed=0, epochs=EPOCHS, batch=BATCH, ridge=0.0):
    """Train one head; return it at the epoch with the best natural validation AUROC (then accuracy).

    x, y: training features (n, d) float32 and labels (n,) int64, already standardized.
    validation: (features, labels) on the same device. No test data enters training or selection.
    ridge: optional isotropic L2 weight penalty strength (0.0 disables it).
    """
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    if (method == 'erm') != (V is None) or (method == 'erm' and lam != 0):
        raise ValueError('erm takes no V and lam=0; penalized methods need V')
    if ridge < 0:
        raise ValueError('ridge must be non-negative')
    if epochs <= WARMUP:
        raise ValueError('epochs must exceed the warmup')
    vx, vy = validation
    if V is not None:
        V = torch.as_tensor(V, device=x.device, dtype=torch.float32)
        V = V[None] if V.ndim == 1 else V
        if not torch.allclose(V @ V.T, torch.eye(len(V), device=V.device), atol=1e-5):
            raise ValueError('V rows must be orthonormal')
    seed_everything(seed)
    head = Head(x.shape[1]).to(x.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, betas=BETAS, eps=EPS, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=WARMUP_FACTOR, total_iters=WARMUP),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs - WARMUP)], milestones=[WARMUP])
    generator = torch.Generator(device=x.device).manual_seed(seed)
    penalty = PENALTIES.get(method)
    labels = vy.cpu().numpy()
    best, state, history = None, None, []
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(len(x), device=x.device, generator=generator)
        for i in range(0, len(x), batch):
            ix = order[i:i + batch]
            loss = F.cross_entropy(head.logits(x[ix]), y[ix])
            if penalty is not None:
                loss = loss + PENALTY_FACTOR * lam * penalty(head, x[ix], V)
            if ridge > 0:
                loss = loss + PENALTY_FACTOR * ridge * ridge_penalty(head)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scheduler.step()
        margins = readout(head, vx)
        row = dict(epoch=epoch, val_auroc=rank_auc(labels, margins), val_accuracy=float(((margins > 0) == labels).mean()))
        history.append(row)
        key = (row['val_auroc'], row['val_accuracy'], -epoch)
        if best is None or key > best:
            best, state = key, {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    head.eval()
    return head, history
