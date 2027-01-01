"""Independent stress tests. No parameters from this module enter the policy."""

import numpy as np


def disturb(image, kind, episode, step):
    if kind == "clean":
        return image
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError
    rng = np.random.default_rng(3817165 + int(episode))
    # Draws are shared across data sources, training seeds and goal settings.
    if kind == "cast":
        # A channel is amplified, another is attenuated. Include clipping and a camera response curve.
        exposure = rng.uniform(0.85, 1.2)
        gain = rng.permutation([rng.uniform(0.44, 0.68), rng.uniform(0.83, 1.04), rng.uniform(1.12, 1.48)])
        gamma = rng.uniform(0.77, 1.31)
        out = 255 * ((image.astype(np.float64) / 255) ** gamma) * exposure * gain + rng.uniform(-5, 5, 3)
    elif kind == "moving":
        # Color and direction of a broad band of light change as the rollout proceeds.
        h, w = image.shape[:2]
        theta = rng.uniform(-np.pi, np.pi) + step * rng.uniform(0.07, 0.16)
        y, x = np.mgrid[:h, :w]
        u = np.cos(theta) * (x / w - 0.5) + np.sin(theta) * (y / h - 0.5)
        side = np.clip(0.5 + u * rng.uniform(2.0, 4.0), 0, 1)
        side = side * side * (3 - 2 * side)
        color = np.cos(theta * 1.31 + np.arange(3) * 2 * np.pi / 3)
        gain = (0.49 + 0.13 * color)[None, None] + side[..., None] * (0.64 - 0.29 * color)[None, None]
        out = image * gain
    else:
        raise ValueError(kind)
    return np.clip(np.rint(np.round(out, 8)), 0, 255).astype(np.uint8)
