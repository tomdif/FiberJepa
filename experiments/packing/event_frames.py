"""Observe unpaired switch events from two camera rigs in offline play.

Joint positions and button states restore logged snapshots in MuJoCo.
The optical learner sees event times and the wrist pose on contact. The
previous state study supplies a reference dictionary for evaluation only.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import lights, lights_fit
from . import protocol as p

CACHE = Path("sources/board/frames")
INPUT = CACHE / "events.npz"
RIGS = ((17.0, 197.0), (107.0, 287.0))
SIDE = 128
GROUPS = {"a": (320, 352, 0), "b": (352, 384, 1), "dev_a": (384, 388, 0), "dev_b": (388, 392, 1)}
COLS = ("qpos", "qvel", "button_states")


def prefix(z, name, count):
    """Read just the first rows of an uncompressed NPY stream inside the ZIP."""
    with z.open(name + ".npy") as f:
        p.check(np.lib.format.read_magic(f) == (1, 0), "NPY format")
        shape, fortype, dtype = np.lib.format.read_array_header_1_0(f)
        p.check(not fortype and count <= shape[0] and dtype.kind in "fbi", "Invalid shape")
        payload = f.read(int(count * np.prod(shape[1:]) * dtype.itemsize))
    return np.frombuffer(payload, dtype=dtype).reshape(count, *shape[1:])


def extract():
    path = lights_fit.PLAY
    p.check(lights_fit.checksum(path) == lights_fit.PIN, "Different play data")
    length = lights_fit.LENGTH
    count = max(v[1] for v in GROUPS.values()) * length
    with ZipFile(path) as z:
        x = prefix(z, "observations", count)
        end = prefix(z, "terminals", count).reshape(-1)
        np.testing.assert_array_equal(np.flatnonzero(end), np.arange(length - 1, count, length))
        bits, depth = lights_fit.switches(x)
        indices = np.flatnonzero(np.any(bits[:-1] != bits[1:], 1) & (end[:-1] == 0)) + 1
        old = indices[indices < lights_fit.COUNT * length]
        ids = indices[indices >= min(v[0] for v in GROUPS.values()) * length]
        pair = np.column_stack((ids - 1, ids))
        # Exclude any repeated binary configuration across training streams.
        # These filters certify disjointness and are not provided to the learner.
        used = {bytes(y) for y in np.packbits(bits[np.r_[old - 1, old]], axis=1)}
        keep = np.zeros(len(pair), bool)
        for lo, hi, _ in GROUPS.values():
            rows = np.flatnonzero((ids >= lo * length) & (ids < hi * length))
            packed = np.packbits(bits[pair[rows]], axis=2)
            valid = [all(bytes(v) not in used for v in q) for q in packed]
            keep[rows] = valid
            used.update(bytes(v) for q in packed[valid] for v in q)
        print("kept", int(keep.sum()), "of", len(pair), flush=True)
        ids = ids[keep]
        pair = pair[keep]
        events = depth[ids].argmin(1)
        arm = x[ids, 12:18].copy()
        data = {k: prefix(z, k, count)[pair].copy() for k in COLS}
        np.testing.assert_array_equal(data["button_states"], bits[pair])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(INPUT, **data, index=ids, event=events, arm=arm)


class Lens:
    """One of two fixed pairs of opposite views. No geometry supplied to the learner."""

    def __init__(self, env):
        import mujoco as mj

        self.b = env.unwrapped
        m = self.b._model
        m.vis.global_.offwidth = SIDE
        m.vis.global_.offheight = SIDE
        m.vis.quality.offsamples = 0
        m.vis.global_.fovy = 40.0
        self.r = mj.Renderer(m, width=SIDE, height=SIDE)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.425, 0, 0.09]
        self.cam.distance = 0.88
        self.cam.elevation = -50.0

    def view(self, rig):
        import mujoco as mj

        out = []
        for a in RIGS[rig]:
            self.cam.azimuth = a
            self.r.update_scene(self.b._data, camera=self.cam)
            for f in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_REFLECTION):
                self.r.scene.flags[f] = False
            out.append(self.r.render())
        return np.stack(out)

    def close(self):
        self.r.close()


def render(name):
    lo, hi, rig = GROUPS[name]
    with np.load(INPUT, allow_pickle=False) as raw:
        rows = (raw["index"] >= lo * lights_fit.LENGTH) & (raw["index"] < hi * lights_fit.LENGTH)
        d = {k: raw[k][rows] for k in raw}
    env = lights.make()
    lights.reset(env, 42, 1)
    lens = Lens(env)
    try:
        start = time.monotonic()
        frames = np.empty((len(d["index"]), 2, 2, SIDE, SIDE, 3), np.uint8)
        for i in range(len(frames)):
            for j in (0, 1):
                env.unwrapped.set_state(*(d[k][i, j] for k in COLS))
                frames[i, j] = lens.view(rig)
        print(
            name,
            len(frames),
            np.bincount(d["event"]).min(),
            p.key(frames),
            round(time.monotonic() - start, 1),
            flush=True,
        )
        np.save(CACHE / f"{name}.npy", frames)
    finally:
        lens.close()
        env.close()


def load(name):
    lo, hi, _ = GROUPS[name]
    with np.load(INPUT, allow_pickle=False) as f:
        mask = (f["index"] >= lo * lights_fit.LENGTH) & (f["index"] < hi * lights_fit.LENGTH)
        d = {k: f[k][mask] for k in ("index", "event", "arm", "button_states")}
    x = np.load(CACHE / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    p.check(
        x.shape == (len(d["event"]), 2, 2, SIDE, SIDE, 3) and x.dtype == np.uint8,
        "Different images",
    )
    return x, d


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("ops", nargs="+", choices=("extract", *GROUPS))
    args = q.parse_args()
    for op in args.ops:
        if op == "extract":
            extract()
        else:
            render(op)
