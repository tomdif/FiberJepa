"""Calibrated shadow measurement on a horizontal grid with vertical faces.

Angles are measured up from the plane, azimuth is an integer quarter-turn.
Only light commands, RGB and the known horizontal camera scale enter infer.
"""

import numpy as np


def visible(height, slope):
    # Directional rays arriving from the left. Each horizontal cell
    # occupies [x-.5,x+.5]. Test the ray through the top face center
    # against the trailing edge of every preceding opaque column.
    x = np.arange(height.shape[-1], dtype=np.float64)
    edge = np.maximum.accumulate(height + (x + 0.5) * slope, axis=-1)
    lit = np.ones_like(height, dtype=bool)
    lit[..., 1:] = (height + x * slope)[..., 1:] >= edge[..., :-1] - 1.0e-10
    return lit


def rot(x, k):
    return np.rot90(x, k, axes=(-2, -1))


def slope(degrees):
    if not 0 < degrees < 90:
        raise ValueError("Expected an elevation above the plane")
    return np.tan(np.radians(degrees))


def render(h, albedo, program, seed, cast=True, spread=0.0, noise=0.0):
    """Orthographic grayscale surface under ambient and oblique diffuse light.

    RGB albedo, matte horizontal tops, no bounce or interreflection.
    Normalize direct irradiance on the unobstructed plane across exposures.
    """
    rng = np.random.default_rng(seed)

    def capture(u):
        if noise:
            u = u + rng.normal(0, noise, u.shape)
        return np.rint(np.clip(u, 0, 255)).astype(np.uint8)

    ref = capture(albedo)
    out = []
    for direction, theta in program:
        if cast:
            u = rot(h, direction)
            rays = [visible(u, slope(theta + delta)) for delta in ([-spread, 0, spread] if spread else [0.0])]
            lit = rot(np.mean(rays, axis=0), -direction)
            # A fifth of the unobstructed irradiance is ambient.
            frame = albedo * (0.20 + 0.80 * lit[..., None])
        else:
            frame = albedo
        out.append(capture(frame))
    return ref, np.stack(out)


def infer(ref, frames, program, mm_per_pixel):
    if frames.shape != (len(program), *ref.shape) or ref.ndim != 3 or ref.shape[-1] != 3 or mm_per_pixel <= 0:
        raise ValueError("Expected an RGB reference, one RGB frame per source direction and a positive scale")
    dark = frames.astype(float).sum(-1) < 0.60 * ref.astype(float).sum(-1)
    # Each run starts just behind a lit edge. At a flat receiving
    # plane the last covered pixel and the next lit pixel bracket
    # its height within one shadow-length sample.
    edge = np.zeros(ref.shape[:2], np.float64)
    obs = []
    for pixels, (k, theta) in zip(dark, program, strict=True):
        d = rot(pixels, k)
        step = slope(theta) * mm_per_pixel
        x = np.arange(d.shape[-1])
        next_lit = np.minimum.accumulate(np.where(~d, x, len(x))[..., ::-1], axis=-1)[..., ::-1]
        length = np.maximum(0, next_lit[..., 1:] - x[:-1] - 1)
        candidate = np.where(~d[..., :-1], np.maximum(0, length - 0.5) * step, 0.0)
        view = rot(edge, k)
        np.maximum(view[..., :-1], candidate, out=view[..., :-1])
        obs.append((k, step, ~d))
    # Any lit receiver has to be high enough to see the lamp over
    # all inferred upstream edges. Propagate these one-sided bounds.
    value = edge.copy()
    for _ in range(8):
        old = value.copy()
        for k, step, lit in obs:
            view = rot(value, k)
            x = np.arange(view.shape[-1])
            horizon = np.maximum.accumulate(view + (x + 0.5) * step, axis=-1)
            need = horizon[..., :-1] - x[1:] * step
            np.maximum(view[..., 1:], need, out=view[..., 1:], where=lit[..., 1:])
        if np.array_equal(old, value):
            break
    return value
