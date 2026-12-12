"""Bounded search around candidate action sequences."""

import torch

from fiber.pro.search import pick


def slope(search, x, g, a, scale):
    """One joint forward pass. Differentiate the per-plan objective."""
    with torch.enable_grad():
        leaf = a.detach().requires_grad_(True)
        values = search.cost(x, g, leaf, scale)
        (grad,) = torch.autograd.grad(values.sum(), leaf)
    # Suppress update components that immediately leave the action box.
    fixed = ((grad < 0) & (a >= 0.999)) | ((grad > 0) & (a <= -0.999))
    delta = torch.where(fixed, 0.0, -grad)
    mag = delta.square().sum((-1, -2), keepdim=True).clamp_min(1e-6).rsqrt()
    return values.detach(), delta * mag


def refine(search, x, g, warm, scale):
    size = search.n
    fresh = "fresh" in search.arm
    initial = search.approach(x, g, size if fresh else 3 * size // 4)
    saved = search.perturb(warm, size // 4, search.jitter * 1.4)
    if fresh:
        saved = torch.where(search.left > 15.0, initial[:, 3 * size // 4 :], saved)
        initial = initial[:, : 3 * size // 4]
    a = torch.cat([initial, saved], 1)
    for i in range(search.iters):
        gradients = "grad" in search.arm and i < search.iters - 1
        if gradients:
            score, step = slope(search, x, g, a, scale)
        else:
            score = search.cost(x, g, a, scale)
        top = score.topk(search.keep, 1, largest=False)
        keep = pick(a, top.indices)
        if i + 1 == search.iters:
            return keep, top.values[:, 0]
        # Keep parent plans. Generate different bounded variations around them.
        a = search.perturb(keep, size, search.jitter * (0.65**i))
        if gradients:
            step = pick(step, top.indices)
            m = size // search.keep
            factor = torch.arange(m, device=step.device, dtype=step.dtype)
            weight = ((factor % 6) / 5).square() * 1.18 + 0.025
            gain = torch.where(factor < 6, 0.0, torch.where(factor < 13, 0.18, 1.0))
            adjust = keep[:, None] + step[:, None] * weight[:, None, None, None]
            mix = (a.unflatten(1, (m, search.keep)) - keep[:, None]) * gain[:, None, None, None]
            variants = torch.where((factor < 1)[:, None, None, None], keep[:, None], adjust + mix)
            a = variants.flatten(1, 2).clamp(-1.0, 1.0)
    raise ValueError("Search requires positive iterations")
