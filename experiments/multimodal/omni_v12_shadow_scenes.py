"""Static height-field families for a cross-appearance correspondence check."""

import numpy as np

from . import omni_v12_shadow_rays as rays

SIZE = 64
MM = 4.0
PROGRAM = [(q, t) for t in (9.0, 24.0, 42.0, 64.0) for q in range(4)]
KINDS = ["one", "clutter", "steps"]
HEIGHTS = [20.0, 28.0, 36.0, 44.0]
S = 77402677
N = 32


def scene(rng, kind):
    y, x = np.mgrid[:SIZE, :SIZE]
    h = np.zeros((SIZE, SIZE))
    count = {"one": 1, "clutter": 5, "steps": 3}[kind]
    for _ in range(count):
        u, v = rng.uniform(16, 48, 2)
        a, b = rng.uniform(3, 10, 2)
        k = rng.uniform(-np.pi, np.pi)
        xx = ((x - u) * np.cos(k) + (y - v) * np.sin(k)) / a
        yy = ((y - v) * np.cos(k) - (x - u) * np.sin(k)) / b
        radius = rng.choice([0, 1, 2])
        d = [np.maximum(abs(xx), abs(yy)), np.hypot(xx, yy), 0.67 * (abs(xx) + abs(yy))][radius]
        z = float(rng.uniform(12, 64))
        if kind == "steps":
            level = np.clip(np.ceil((1.0 - d) * 4), 0, 4) / 4
        else:
            level = (d < 1).astype(float)
        h = np.maximum(h, z * level)
    # Albedo is independent of the terrain. Top-down appearance alone
    # is deliberately uninformative to isolate information from shadows.
    texture = rng.uniform(72, 208, (SIZE, SIZE, 3))
    return h, texture


def produce(index, kind, family):
    rng = np.random.default_rng(S + index + 100 * KINDS.index(family))
    h, a = scene(rng, family)
    h = h / h.max()
    alt = rng.uniform(72.0, 208.0, a.shape)
    phases = [((index % 4), 42.0)] * 16 if kind == "fixed" else PROGRAM
    target = int(rng.integers(len(HEIGHTS)))
    seeds = rng.integers(0, 2**31, size=2)
    frames = []
    for j, height in enumerate([HEIGHTS[target], *HEIGHTS]):
        is_template = int(j > 0)
        ref, lit = rays.render(
            h * height / MM,
            a if j == 0 else alt,
            phases,
            int(seeds[is_template]),
            cast=kind != "uncast",
            spread=1.0,
            noise=2.0,
        )
        frames.append(np.concatenate((ref[None], lit)))
    return target, np.stack(frames)
