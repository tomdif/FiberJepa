"""Calibrated, pulled-back front camera and public offline archives."""

from __future__ import annotations

import numpy as np

from .bench import LIMIT, NAMES, ROOT, nc
from .vision import FOCAL

PITCH = np.arctan2(0.342, 0.940) - np.pi / 36
SP, CP = np.sin(PITCH), np.cos(PITCH)
SOURCE = np.array([1.287, 0, 0.509])
POS = SOURCE + 0.10 * np.array([CP, 0.0, SP])
LARGE_LIMIT = {4: 1000, 8: 1500}


def camera(count):
    if count not in LARGE_LIMIT:
        raise ValueError(count)
    return dict(
        source_name="front",
        render_name="front_pixels",
        local_x_up_degrees=5.0,
        pullback_m=0.1,
        width=224,
        height=224,
        source_position=SOURCE.tolist(),
        position=POS.tolist(),
        fov=45.0,
        aa_samples=4,
    )


def make(count, seed=0):
    register()
    key = f"rgb{count}"
    nc.GROUPS[key] = dict(
        mode="rgb", cube_count=count, max_episode_steps=LARGE_LIMIT[count], camera=camera(count)
    )
    env, cal = nc.make_env(key, seed)
    return env


def register():
    nc.CUBE_NAMES.update({8: "octuple"})
    NAMES.update({8: "octuple"})
    LIMIT.update(LARGE_LIMIT)


def play(count, validation=False, part=0):
    register()
    extra = f"-{part:03}" if count == 8 else ""
    return ROOT / f"cube-{NAMES[count]}-play-v0{extra}{'-val' if validation else ''}.npz"


def project(p):
    x, y, z = np.moveaxis(p, -1, 0)
    dx, dz = POS[0] - x, POS[2] - z
    depth = CP * dx + SP * dz
    return np.stack([111.5 + FOCAL * y / depth, 111.5 + FOCAL * (CP * dz - SP * dx) / depth], -1)


def unproject(uv, z):
    u, v = np.moveaxis((uv - 111.5) / FOCAL, -1, 0)
    t = (POS[2] - z) / (SP + CP * v)
    return np.stack([POS[0] - t * (CP - SP * v), t * u, z], -1)
