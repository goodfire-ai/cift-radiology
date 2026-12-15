"""Grad-CAM and FORGrad maps of ERM vs. CIFT heads through a frozen ViT, verified with ROAD.

Template for any frozen Vision Transformer encoder (e.g., RAD-DINO on chest radiographs). What must
match how your cached features were extracted:
  encoder   the frozen ViT the features came from
  block     the module whose *input* tokens to tap (the last transformer block)
  prefix    non-patch tokens before the patch grid (1 for CLS; +4 if the ViT uses 4 registers)
  grid      patch grid side: image side / patch size (518 / 14 = 37 for RAD-DINO; 224 / 16 = 14)
  pool      tokens -> the feature vector the linear head was trained on (e.g., CLS + mean patch)
  pixels    float (n, 3, H, W) tensor normalized identically to feature extraction

    python examples/attribution_vit.py --demo     # tiny random ViT, verifies the plumbing on CPU

With your own model, replace `demo_setup` and pass a fitted `CIFTResult` (`run_cift(...)` or `CIFTResult.load`).
"""
import argparse

import numpy as np
import torch

from cift import attribution as A


def encode(model, block, pool, pixels):
    """Run the encoder with a differentiable leaf at `block`'s input; return (feature, leaf)."""
    with A.TokenTap(block) as tap:
        feature = pool(model(pixels))
    return feature.float(), tap.leaf


def image_maps(model, block, pool, pixels, readouts, prefix, grid):
    """{role: {'gradcam', 'forgrad'}} for each role's readouts [(w, b)], e.g. erm, cift, confound."""
    feature, leaf = encode(model, block, pool, pixels)
    return {role: A.maps(feature, leaf, r, prefix, grid) for role, r in readouts.items()}


def road_check(model, pool, image, cam, readouts, to_pixels, patch, key=''):
    """ROAD curve for one image (h, w, 3) on [0, 1] and its (grid, grid) map, seed-mean margin."""
    W = torch.stack([w for w, _ in readouts], 1)
    B = torch.stack([b for _, b in readouts])

    @torch.no_grad()
    def score(images):
        return ((pool(model(to_pixels(images))).float() @ W + B).mean(1)).numpy()

    return A.road(image, cam, score, patch, key)


def demo_setup():
    """A small random DINOv2 from transformers standing in for a frozen ViT encoder."""
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
    cfg = Dinov2WithRegistersConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                                    image_size=56, patch_size=14, num_register_tokens=4)
    model = Dinov2WithRegistersModel(cfg).eval()
    prefix, grid = 1 + 4, 56 // 14
    pool = lambda out: torch.cat([out.last_hidden_state[:, 0], out.last_hidden_state[:, prefix:].mean(1)], 1)
    run = lambda pixels: model(pixel_values=pixels)
    return run, model.encoder.layer[-1], pool, prefix, grid, 14


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--demo', action='store_true', required=True)
    p.parse_args()
    torch.manual_seed(0)
    run, block, pool, prefix, grid, patch = demo_setup()
    images = np.random.default_rng(0).random((2, 56, 56, 3)).astype(np.float32)
    to_pixels = lambda ims: torch.as_tensor((np.asarray(ims) - 0.5) / 0.25).permute(0, 3, 1, 2).float()
    d = 64
    readouts = {role: [(torch.randn(d), torch.zeros(())) for _ in range(3)] for role in ('erm', 'cift')}
    readouts['confound'] = [(torch.randn(d), torch.zeros(()))]
    out = image_maps(run, block, pool, to_pixels(images), readouts, prefix, grid)
    for role, m in out.items():
        print(role, {k: tuple(v.shape) for k, v in m.items()})
    change = out['cift']['gradcam'] - out['erm']['gradcam']
    print('CIFT minus ERM Grad-CAM, image 0:\n', change[0].numpy().round(3))
    curve = road_check(run, pool, images[0], out['erm']['gradcam'][0].numpy(), readouts['erm'], to_pixels, patch, key='img0')
    print('ROAD (ERM head):', {k: np.round(v, 3).tolist() for k, v in curve.items()})
