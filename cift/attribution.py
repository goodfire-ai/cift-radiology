"""Where in the image a head reads: gradient attributions of a linear readout through a frozen ViT.

The head is linear on a pooled feature, so it is first written as a map of the *raw* feature,
margin = f @ w + b (`CIFTResult.raw_readouts`, scaled to unit validation spread so heads compare).
The encoder is rerun with a differentiable leaf at one block's input tokens (`TokenTap`; the last
block's input is where every patch token still reaches both a CLS and a mean-patch feature) and two
maps are taken on the patch grid:

    gradcam   centred Grad-CAM: relu of sum_c (mean-over-patches gradient)_c x (activation_c minus its
              mean over patches). Centring removes what every patch shares, so the map shows where
              the image differs, not the constant offset. Per head, then averaged over seeds.
    forgrad   signed gradient x activation with the gradient low-passed over the patch grid
              (FORGrad, Muzellec et al. 2024). Linear in the head, so the seed-mean head is mapped.

Draw the map of the ERM head, the CIFT head minus ERM's (where the penalty changed the reading), and
the confound direction's own map (`confound_readout`: where the confound is read). The same
centred gradient x activation scores items for a linear head on mean-pooled embeddings
(`tile_scores`).

Check a map before trusting it: `road` removes the most relevant patches first and fills them by
noisy linear imputation (ROAD; Rong, Leemann et al., ICML 2022). A faithful map loses margin much
faster than removing random patches does.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch


class TokenTap:
    """Make one transformer block's input tokens a differentiable float32 leaf.

        tap = TokenTap(model.blocks[-1])                    # timm
        tap = TokenTap(model.encoder.layer[-1])             # Hugging Face ViT / DINOv2
        with tap:
            feature = pool(model(pixels))                   # your own pooling, as the cached features were made
        leaf = tap.leaf                                     # (n, prefix + patches, c)

    Works under autocast: the leaf is float32 and cast back to the block's dtype on the way in.
    """

    def __init__(self, block):
        self.block, self.leaf, self.handle = block, None, None

    def _hook(self, module, args, kwargs):
        if args:
            x, rest = args[0], args[1:]
        else:
            x, rest = kwargs.pop('hidden_states'), ()
        self.leaf = x.detach().float().requires_grad_(True)
        y = self.leaf.to(x.dtype)
        return ((y,) + tuple(rest), kwargs) if args else ((), dict(kwargs, hidden_states=y))

    def __enter__(self):
        self.handle = self.block.register_forward_pre_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def _grad(leaf, value):
    g, = torch.autograd.grad(value.sum(), leaf, retain_graph=True)
    return g


def gradcam_tokens(acts, grads):
    """Centred Grad-CAM over tokens: (n, m, c) activations and gradients -> (n, m), non-negative."""
    weights = grads.mean(1, keepdim=True)
    return torch.relu((weights * (acts - acts.mean(1, keepdim=True))).sum(-1))


def to_grid(tokens, prefix, grid):
    """(n, prefix + h*w, c) tokens -> (n, c, h, w) patch maps, dropping CLS and register tokens."""
    h, w = (grid, grid) if isinstance(grid, int) else grid
    return tokens[:, prefix:].transpose(1, 2).reshape(len(tokens), -1, h, w)


def lowpass(maps, radius):
    """Keep the Fourier components of each (.., h, w) map within `radius` bins of zero frequency."""
    f = torch.fft.fftshift(torch.fft.fft2(maps), dim=(-2, -1))
    r0 = torch.arange(maps.shape[-2], device=maps.device) - maps.shape[-2] // 2
    r1 = torch.arange(maps.shape[-1], device=maps.device) - maps.shape[-1] // 2
    mask = ((r0[:, None] ** 2 + r1[None] ** 2) <= radius ** 2).to(f.dtype)
    return torch.fft.ifft2(torch.fft.ifftshift(f * mask, dim=(-2, -1))).real


def gradcam(leaf, value, prefix, grid, zero_patches=None):
    """Centred Grad-CAM of a scalar-per-image `value` on the patch grid: (n, h, w).

    `zero_patches`: optional iterable of `(row, col)` coordinates set to zero before returning
    (e.g. `((0, 0), (0, -1))` for RAD-DINO's two high-norm top-corner tokens).
    """
    a, g = to_grid(leaf.detach(), prefix, grid), to_grid(_grad(leaf, value), prefix, grid)
    n, c, h, w = a.shape
    flat = lambda t: t.reshape(n, c, h * w).transpose(1, 2)
    cam = gradcam_tokens(flat(a), flat(g)).reshape(n, h, w)
    if zero_patches:
        cam = cam.clone()
        for r, col in zero_patches:
            cam[:, r, col] = 0.0
    return cam


def forgrad(leaf, value, prefix, grid, radius=2):
    """Low-passed gradient x activation, signed: (n, h, w)."""
    a, g = to_grid(leaf.detach(), prefix, grid), to_grid(_grad(leaf, value), prefix, grid)
    return (lowpass(g, radius) * a).sum(1)


def maps(feature, leaf, readouts, prefix, grid, zero_patches=None):
    """Both maps for one set of readouts [(w, b)] (one per seed) on a batch already run through a tap.

    `feature` (n, d) must be computed from `leaf` inside the tap. Returns {'gradcam', 'forgrad'}: (n, h, w).
    """
    dev = feature.device
    rs = [(w.to(dev), b.to(dev)) for w, b in readouts]
    cam = torch.stack([gradcam(leaf, feature @ w + b, prefix, grid, zero_patches=zero_patches) for w, b in rs]).mean(0)
    mean_w = torch.stack([w for w, _ in rs]).mean(0)
    return {'gradcam': cam.detach(), 'forgrad': forgrad(leaf, feature @ mean_w, prefix, grid).detach()}


def confound_readout(result, X_validation, variant='plain'):
    """The confound direction as a raw-feature readout [(w, 0)] at unit validation spread, to map where
    the confound itself is read. Spans use their first atom."""
    s = result.directions.scaler
    mean, scale = (torch.as_tensor(a, dtype=torch.float32) for a in (s.mean, s.scale))
    c = torch.as_tensor(result.directions.variants[variant][0], dtype=torch.float32)
    z = (torch.as_tensor(X_validation, dtype=torch.float32) - mean) / scale
    c = c / (z @ c).std()
    return [(c / scale, -(mean / scale) @ c)]


def tile_scores(tiles, readouts, pool=lambda t: t.mean(1)):
    """Item-level centred gradient x activation for a linear head on pooled multi-instance embeddings.

    tiles: (n_examples, n_items, d) raw per-item/tile features; `pool` maps them to the pooled
    feature the head was trained on. Returns (n_examples, n_items), the seed-mean of each readout's
    centred Grad-CAM over items.
    """
    leaf = torch.as_tensor(tiles, dtype=torch.float32).detach().requires_grad_(True)
    f = pool(leaf)
    out = [gradcam_tokens(leaf.detach(), _grad(leaf, f @ w.to(f.device) + b.to(f.device))) for w, b in readouts]
    return torch.stack(out).mean(0)


# ---------------------------------------------------------------- ROAD: is the map faithful?

NEIGHBOURS = (((1, 1), 1 / 12), ((0, 1), 1 / 6), ((-1, 1), 1 / 12), ((1, -1), 1 / 12), ((0, -1), 1 / 6),
              ((-1, -1), 1 / 12), ((1, 0), 1 / 6), ((-1, 0), 1 / 6))
FRACTIONS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def _seed(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


def impute(image, removed, seed=0, noise=0.01):
    """ROAD's noisy linear imputation: each removed pixel is the weighted mean of its 8 neighbours,
    solved jointly, plus N(0, noise). `image` (h, w) or (h, w, channels) on a [0, 1] scale."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    if image.ndim == 3:
        return np.stack([impute(image[..., k], removed, seed + k, noise) for k in range(image.shape[-1])], -1)
    h, w = image.shape
    idx = np.flatnonzero(removed.ravel())
    n = len(idx)
    if n == 0:
        return image.astype(np.float32)
    var = -np.ones(h * w, int)
    var[idx] = np.arange(n)
    r, c = np.divmod(idx, w)
    flat = image.ravel().astype(np.float64)
    rows, cols, vals, diag, b = [], [], [], np.zeros(n), np.zeros(n)
    for (dr, dc), wt in NEIGHBOURS:
        rr, cc = r + dr, c + dc
        ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        diag[ok] += wt
        j = rr[ok] * w + cc[ok]
        e = np.flatnonzero(ok)
        unknown = var[j] >= 0
        rows.append(e[unknown]); cols.append(var[j[unknown]]); vals.append(np.full(unknown.sum(), wt))
        b[e[~unknown]] -= wt * flat[j[~unknown]]
    a = sp.csc_matrix((np.concatenate(vals + [-diag]), (np.concatenate(rows + [np.arange(n)]),
                       np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
    out = flat.copy()
    out[idx] = spsolve(a, b) + noise * np.random.default_rng(seed).standard_normal(n)
    return out.reshape(h, w).astype(np.float32)


def removal_masks(cam, patch, key='', fractions=FRACTIONS):
    """{(order, fraction): pixel mask} removing patches most-relevant-first ('morf') by `cam` (h, w) or
    in a fixed random order ('random'). Ties are broken by a fixed jitter seeded by `key`."""
    gh, gw = cam.shape
    ranks = {'morf': np.lexsort((np.random.default_rng(_seed('morf', key)).random(cam.size), -cam.ravel())),
             'random': np.random.default_rng(_seed('random', key)).permutation(cam.size)}
    out = {}
    for order, rank in ranks.items():
        for p in fractions:
            keep = np.zeros(cam.size, bool)
            keep[rank[:int(round(p * cam.size))]] = True
            out[(order, p)] = np.kron(keep.reshape(gh, gw), np.ones((patch, patch), bool))
    return out


def road(image, cam, score, patch, key='', fractions=FRACTIONS, noise=0.01):
    """Margin of `score` on the intact image and after removing each fraction of patches by `cam`
    and at random. `score(images)` takes a (k, h, w[, ch]) float array on [0, 1] and returns k margins.

    Returns {'original': float, 'morf': [...], 'random': [...]}, one value per fraction. Report the
    drop original - removed in units of the validation margin spread; MoRF should fall well below random.
    """
    ms = removal_masks(cam, patch, key, fractions)
    keys = [(o, p) for o in ('morf', 'random') for p in fractions]
    filled = [impute(image, ms[k], _seed('noise', key, *k), noise) for k in keys]
    margins = np.asarray(score(np.stack([image.astype(np.float32)] + filled)), dtype=float)
    return {'original': float(margins[0]),
            **{o: [float(margins[1 + keys.index((o, p))]) for p in fractions] for o in ('morf', 'random')}}
