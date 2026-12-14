"""Generate and independently replay timed, contact-free reaches on a simulated arm.

This is a new movement experiment inside OGBench. No OGBench task score is
collected. The same geometric goal and starting arm are used for each profile.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

from fiberjepa.steering import DURATIONS, _pulse

from ..packing import cameras, press
from ..packing import protocol as proto

ROOT = Path("results/multimodal/tempo")
SEEN = (0, 2, 3, 4)
CODES = tuple(range(6))
WARM = 32
STEPS = 28
SPLITS = dict(
    teach=(64, 4, 90, -37, SEEN),
    check=(16, 4, 90, -37, SEEN),
    new=(128, 4, 90, -37, CODES),
    turn=(128, 8, 25, -59, CODES),
)
LOCK = Path("benchmarks/multimodal/frozen/tempo.json")


def seeds():
    total = sum(k[0] for k in SPLITS.values())
    rng = np.random.default_rng(638275409)
    values = rng.integers(1, 2**31 - 1, total).tolist()
    proto.check(len(set(values)) == total and 4012 not in values, "Nonunique seed")
    plan = {}
    for k, (n, *_) in SPLITS.items():
        plan[k], values = values[:n], values[n:]
    return plan


def route(seed):
    rng = np.random.default_rng([seed, 739041])
    mid = rng.uniform([0.383, -0.087, 0.159], [0.467, 0.087, 0.207])
    angle = rng.uniform(-np.pi, np.pi)
    tilt = rng.uniform(-0.36, 0.36)
    length = rng.uniform(0.115, 0.155)
    d = length * np.array(
        [np.cos(angle) * np.cos(tilt), np.sin(angle) * np.cos(tilt), np.sin(tilt)]
    )
    return mid - d / 2, mid + d / 2


def schedule(code):
    if code not in CODES:
        raise ValueError("Unknown movement")
    n = DURATIONS[code // 2]
    return np.r_[_pulse(n, 1.0, bool(code % 2)).cumsum(), np.ones(STEPS - n)]


class Lens:
    """One fixed external view. Downsample 2 by 2 pixels with uniform weights."""

    def __init__(self, r, azimuth, elevation):
        import mujoco as mj

        self.base = r
        r._model.vis.quality.offsamples = 0
        r._model.vis.global_.fovy = 40
        self.viewer = mj.Renderer(r._model, width=128, height=128)
        self.eye = mj.MjvCamera()
        mj.mjv_defaultCamera(self.eye)
        self.eye.type = mj.mjtCamera.mjCAMERA_FREE
        self.eye.lookat[:] = (0.425, 0.0, 0.16)
        self.eye.distance = 0.87
        self.eye.azimuth = azimuth
        self.eye.elevation = elevation

    def __call__(self):
        import mujoco as mj

        self.viewer.update_scene(self.base._data, camera=self.eye)
        for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_REFLECTION):
            self.viewer.scene.flags[flag] = False
        rgb = self.viewer.render()
        return ((rgb.reshape(64, 2, 64, 2, 3).sum((1, 3)) + 2) // 4).astype(np.uint8)

    def close(self):
        self.viewer.close()


def one(env, n, cam, controller, seed, code, replay=None):
    from fiber.multi.policy import metric

    x, _ = proto.reset(env, n, seed, 2)
    start, goal = route(seed)
    yaw = np.arctan2(x[16], x[15])
    actions, arms, images = [], [x[:19].copy()], []
    if replay is None:
        controller.reset()

    def advance(point):
        if replay is None:
            act = controller(arms[-1], point, yaw, 0.95)
        else:
            act = replay[len(actions)]
        obs, _, done = proto.step(env, act)
        proto.check(not done, "Unexpected benchmark termination")
        arms.append(obs[:19].copy())
        actions.append(act.copy())

    for _ in range(WARM):
        advance(start)
    images.append(cam())
    origin = metric(arms[-1][12:15])
    for q in schedule(code):
        advance(origin + (goal - origin) * q)
        images.append(cam())
    return dict(arm=np.stack(arms), action=np.stack(actions), rgb=np.stack(images))


def file(split, j):
    return ROOT / "reaches" / split / f"{j:03d}.npz"


def read(split, j):
    with np.load(file(split, j), allow_pickle=False) as f:
        d = dict(f)
    codes = SPLITS[split][-1]
    n = len(codes)
    np.testing.assert_array_equal(d["code"], codes)
    np.testing.assert_array_equal(d["seed"], seeds()[split][j])
    np.testing.assert_allclose(d["route"], route(int(d["seed"])), atol=1e-14, rtol=0)
    for field, shape in dict(
        arm=(n, WARM + STEPS + 1, 19), action=(n, WARM + STEPS, 5), rgb=(n, STEPS + 1, 64, 64, 3)
    ).items():
        x = d[field]
        proto.check(x.shape == shape and np.isfinite(x).all(), "Invalid record")
        end = {"arm": WARM + 1, "action": WARM, "rgb": 1}[field]
        common = x[:, :end]
        proto.check(bool(np.all(common == common[0])), "Unmatched starts")
    proto.check(
        d["rgb"].dtype == np.uint8 and np.abs(d["action"]).max() <= 1, "Sensor or action bounds"
    )
    return d


def record(env, n, cam, ctrl, op, split, j):
    seed = seeds()[split][j]
    codes = SPLITS[split][-1]
    dest = file(split, j)
    if op == "capture":
        records = [one(env, n, cam, ctrl, seed, k) for k in codes]
        data = {k: np.stack([r[k] for r in records]) for k in records[0]}
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            np.savez_compressed(f, seed=seed, route=route(seed), code=codes, **data)
    d = read(split, j)
    if op == "replay":
        for i, k in enumerate(codes):
            again = one(env, n, cam, None, seed, k, d["action"][i])
            for name, x in again.items():
                np.testing.assert_array_equal(x, d[name][i])
        if j % 8 == 0:
            for i, k in enumerate(codes):
                again = one(env, n, cam, ctrl, seed, k)
                np.testing.assert_array_equal(again["action"], d["action"][i])
        proof = dict(
            sha256=proto.digest(dest),
            images=len(codes) * (STEPS + 1),
            commands=len(codes) * (WARM + STEPS),
            recomputed=j % 8 == 0,
        )
        receipt = dest.with_suffix(".json")
        if receipt.exists():
            proto.check(proof == json.loads(receipt.read_text()), "Changed replay")
        else:
            receipt.write_text(json.dumps(proof, indent=2) + "\n")
    return j


def block(item):
    op, split, ids = item
    _, n, az, el, _ = SPLITS[split]
    torch.set_num_threads(1)
    env = cameras.camera_env(n)
    proto.reset(env, n, seeds()[split][ids[0]], 2)
    proto.check(env.unwrapped._control_timestep == 0.05, "Bad timestep")
    cam = Lens(env.unwrapped, az, el)
    try:
        ctrl = press.Motion(press.system())
        return [record(env, n, cam, ctrl, op, split, j) for j in ids]
    finally:
        cam.close()
        env.close()


def main(op, splits, workers, start=0, stop=None):
    for split in splits:
        if split in ("new", "turn"):
            from . import tempo_lock

            tempo_lock.verify()
        jobs = list(range(SPLITS[split][0]))[start:stop]
        proto.check(bool(jobs) and workers > 0, "Empty work")
        tasks = [(op, split, jobs[i::workers]) for i in range(min(len(jobs), workers))]
        then = time.monotonic()
        count = 0
        with multiprocessing.get_context("spawn").Pool(len(tasks)) as pool:
            for done in pool.imap_unordered(block, tasks):
                count += len(done)
                print(op, split, count, len(jobs), round(time.monotonic() - then, 2), flush=True)
        proto.check(count == len(jobs), "Missing reach")


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("capture", "replay"))
    q.add_argument("splits", choices=SPLITS, nargs="+")
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--start", type=int, default=0)
    q.add_argument("--stop", type=int)
    main(**vars(q.parse_args()))
