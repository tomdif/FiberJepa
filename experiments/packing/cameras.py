"""Four fixed RGB views, all acquisition handled outside the planning process.

No depth, segmentation, success colors, labels or target overlays.
The calibration is defined in metres and is shared across cube counts.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

SIDE = 448
FOV = 40.0
TARGET = np.array([0.425, 0.0, 0.043])
DISTANCE = 1.135
ELEVATION = -54.0
ANGLES = (146.0, -146.0, 56.0, -56.0)
PIXEL = (SIDE - 1) * 0.5


@lru_cache
def geometry():
    a = np.deg2rad(ANGLES)
    e = np.deg2rad(ELEVATION)
    x, y = np.cos(a), np.sin(a)
    forward = np.stack([x * np.cos(e), y * np.cos(e), np.full(len(a), np.sin(e))], 1)
    up = np.stack([-x * np.sin(e), -y * np.sin(e), np.full(len(a), np.cos(e))], 1)
    eye = TARGET[None] - DISTANCE * forward
    f = (SIDE / 2) / np.tan(np.deg2rad(0.5 * FOV))
    return eye, forward, up, np.cross(forward, up), f


def project(xyz):
    """An array of points in metres -> (camera, point, column and row)."""
    eye, d, u, r, f = geometry()
    diff = np.asarray(xyz)[None] - eye[:, None]
    depth = (diff * d[:, None]).sum(-1)
    return (
        PIXEL
        + f
        * np.stack(((diff * r[:, None]).sum(-1), -(diff * u[:, None]).sum(-1)), -1)
        / depth[:, :, None]
    )


def backproject(i, uv, z):
    """One camera, any number of pixels at each candidate horizontal plane."""
    eye, d, u, r, f = geometry()
    q = (np.asarray(uv) - PIXEL) / f
    ray = d[i] + r[i] * q[:, 0:1] - u[i] * q[:, 1:2]
    return eye[i, :2] + (np.asarray(z).reshape(-1, 1, 1) - eye[i, 2]) * (ray[:, :2] / ray[:, 2:])


def camera_env(n):
    from . import protocol

    env = protocol.make(n)
    env.unwrapped._visualize_info = False
    return env


class Cameras:
    def __init__(self, env):
        import mujoco as mj

        self.base = env.unwrapped
        if self.base._visualize_info:
            raise ValueError("Turn off goal overlays before reset")
        model = self.base._model
        model.vis.global_.offwidth = SIDE
        model.vis.global_.offheight = SIDE
        model.vis.quality.offsamples = 0
        model.vis.global_.fovy = FOV
        self.r = mj.Renderer(model, width=SIDE, height=SIDE)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = TARGET
        self.cam.distance = DISTANCE
        self.cam.elevation = ELEVATION
        self.verified = False

    def __call__(self):
        """Read color only. Camera definitions never depend on the objects."""
        import mujoco as mj

        result = []
        for i, az in enumerate(ANGLES):
            self.cam.azimuth = az
            self.r.update_scene(self.base._data, camera=self.cam)
            for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_REFLECTION):
                self.r.scene.flags[flag] = False
            # Lower the exposure uniformly before the eight-bit framebuffer
            # clips bright faces. The underlying model lights remain unchanged.
            for light in self.r.scene.lights[: self.r.scene.nlight]:
                for channel in (light.ambient, light.diffuse, light.specular):
                    channel[:] *= 0.5
            if not self.verified:
                c = self.r.scene.camera
                xyz = np.mean([v.pos for v in c], axis=0)
                e, d, u, _, f = geometry()
                for actual, expected in [
                    (xyz, e[i]),
                    (c[0].forward, d[i]),
                    (c[0].up, u[i]),
                    (SIDE * c[0].frustum_near / (c[0].frustum_top - c[0].frustum_bottom), f),
                ]:
                    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)
            result.append(self.r.render())
        self.verified = True
        return np.stack(result)

    def close(self):
        self.r.close()
