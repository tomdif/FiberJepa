"""Matched study of new durations, sight lines and paths in a simulated arm."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import torch

from fiberjepa import clock
from fiberjepa.steering import _pulse

from ..packing import cameras, press
from ..packing import protocol as p
from . import clock_features as features
from . import clock_fit as fit
from . import tempo_capture as old
from . import tempo_lock

ROOT = features.ROOT / "reaches"
LOCK = Path("benchmarks/multimodal/frozen/clock.json")
DURATIONS = ((19, 21, 23), (15, 17), (10, 11, 13))
VIEWS = {"reference": (0, 0), "angle": (0, 1), "pace": (1, 0), "both": (1, 1), "arc": (2, 1)}
N = 128


def seeds():
    ids = np.random.default_rng(58514493).integers(1, 2**31 - 1, N).tolist()
    used = {i for row in old.seeds().values() for i in row} | {4012}
    p.check(len(set(ids)) == N and not used.intersection(ids), "A repeated start")
    return ids


def setup(seed):
    rng = np.random.default_rng([8389104, seed])
    times = np.array([rng.choice(options) for options in DURATIONS])
    pose = rng.uniform([0.0, -72.0, 0.79], [360.0, -30.0, 1.04])
    side = rng.choice([-1, 1])
    return times, pose, side


def spec():
    earlier = tempo_lock.verify()
    paths = [
        Path(k)
        for k in (
            "fiberjepa/clock.py",
            "experiments/multimodal/clock_fit.py",
            "experiments/multimodal/clock_features.py",
            "experiments/multimodal/clock_reaches.py",
        )
    ]
    paths.extend(features.FOLDER / f"{split}.npz" for split in features.OLD)
    return dict(
        parent=earlier,
        sources={str(path): p.digest(path) for path in paths},
        coefficients=fit.verify(),
        starts=seeds(),
        durations=[list(row) for row in DURATIONS],
        fixed=list(clock.TIMES),
        systems={k: list(v) for k, v in fit.READ.items()},
        primary=dict(
            split="both",
            codes=[1, 5],
            first="shared",
            second="absolute",
            metric="success_points",
            seed=7459302,
            draws=20000,
        ),
        secondary=[
            "clock ticks, mean absolute error",
            "detail correction",
            "four changes",
            "single sensor and no power",
            "fixed, new camera, duration only and curved",
        ],
    )


def verify():
    p.check(json.loads(LOCK.read_text()) == spec(), "Changed registration")
    return p.digest(LOCK)


def duration_targets(j, split):
    m, _ = VIEWS[split]
    return np.repeat(clock.TIMES if m == 0 else setup(seeds()[j])[0], 2)


def points(start, end, n, smooth, side):
    phase = np.r_[_pulse(int(n), 1.0, bool(smooth)).cumsum(), np.ones(old.STEPS - int(n))]
    d = end - start
    across = np.array([-d[1], d[0], 0.0])
    return start + np.outer(phase, d) + 0.2 * side * np.outer(np.sin(np.pi * phase), across)


def one(env, lens, ctrl, seed, code, mode, replay=None):
    from fiber.multi.policy import metric

    x, _ = p.reset(env, 8, seed, 2)
    start, end = old.route(seed)
    different, pose, side = setup(seed)
    n = (clock.TIMES if mode == 0 else different)[code // 2]
    yaw = np.arctan2(x[16], x[15])
    actions, arms, pictures = [], [x[:19].copy()], []
    if replay is None:
        ctrl.reset()

    def move(target):
        u = ctrl(arms[-1], target, yaw, 0.95) if replay is None else replay[len(actions)]
        obs, _, done = p.step(env, u)
        p.check(not done, "Unexpected task termination")
        arms.append(obs[:19].copy())
        actions.append(u.copy())

    def frames():
        rgb = []
        for az, el, distance in [(90, -37, 0.87), pose] if mode < 2 else [pose]:
            lens.eye.azimuth = az
            lens.eye.elevation = el
            lens.eye.distance = distance
            rgb.append(lens())
        pictures.append(np.stack(rgb))

    for _ in range(old.WARM):
        move(start)
    frames()
    origin = metric(arms[-1][12:15])
    for goal in points(origin, end, n, code % 2, side if mode == 2 else 0):
        move(goal)
        frames()
    return dict(arm=np.stack(arms), action=np.stack(actions), rgb=np.stack(pictures, axis=1))


def file(j):
    return ROOT / f"{j:03d}.npz"


def load(j):
    seed = seeds()[j]
    with np.load(file(j), allow_pickle=False) as f:
        d = dict(f)
    duration, pose, side = setup(seed)
    for k, v in dict(seed=seed, times=duration, pose=pose, sign=side, codes=old.CODES).items():
        np.testing.assert_array_equal(d[k], v)
    np.testing.assert_allclose(d["route"], old.route(seed), atol=1e-14, rtol=0)
    for k, expected in dict(
        arm=(3, 6, 61, 19),
        action=(3, 6, 60, 5),
        fixed=(2, 6, 29, 64, 64, 3),
        varied=(3, 6, 29, 64, 64, 3),
    ).items():
        x = d[k]
        p.check(x.shape == expected and np.isfinite(x).all(), "Invalid trajectory")
        initial = x[:, :, : {"arm": 33, "action": 32, "fixed": 1, "varied": 1}[k]]
        p.check(np.all(initial == initial[:1, :1]), "Inconsistent initial conditions")
    p.check(
        d["fixed"].dtype == d["varied"].dtype == np.uint8 and np.abs(d["action"]).max() <= 1,
        "Limits",
    )
    return d


def receipt(j):
    return dict(
        sha256=p.digest(file(j)), recomputed=j % 8 == 0, commands=3 * 6 * 60, frames=5 * 6 * 29
    )


def view(kind, j):
    m, az = VIEWS[kind]
    d = load(j)
    audit = file(j).with_suffix(".json")
    p.check(json.loads(audit.read_text()) == receipt(j), "Missing replay")
    return dict(
        arm=d["arm"][m],
        action=d["action"][m],
        rgb=d["varied" if az else "fixed"][m],
        route=d["route"],
    )


def capture(env, lens, ctrl, j, op):
    seed = seeds()[j]
    path = file(j)
    if op == "capture":
        packets = [[one(env, lens, ctrl, seed, k, m) for k in old.CODES] for m in range(3)]
        arm, action = [
            np.stack([[v[key] for v in line] for line in packets]) for key in ("arm", "action")
        ]
        fixed = np.stack([[v["rgb"][0] for v in line] for line in packets[:2]])
        varied = np.stack([[v["rgb"][-1] for v in line] for line in packets])
        duration, pose, sign = setup(seed)
        ROOT.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            np.savez_compressed(
                f,
                seed=seed,
                route=old.route(seed),
                sign=sign,
                times=duration,
                pose=pose,
                codes=old.CODES,
                arm=arm,
                action=action,
                fixed=fixed,
                varied=varied,
            )
    d = load(j)
    if op == "replay":
        for m in range(3):
            for k in old.CODES:
                tape = d["action"][m, k]
                x = one(env, lens, None, seed, k, m, replay=tape)
                np.testing.assert_array_equal(x["arm"], d["arm"][m, k])
                np.testing.assert_array_equal(x["rgb"][-1], d["varied"][m, k])
                if m < 2:
                    np.testing.assert_array_equal(x["rgb"][0], d["fixed"][m, k])
                if j % 8 == 0:
                    np.testing.assert_array_equal(one(env, lens, ctrl, seed, k, m)["action"], tape)
        audit = path.with_suffix(".json")
        if audit.exists():
            p.check(json.loads(audit.read_text()) == receipt(j), "Replay changed")
        else:
            audit.write_text(json.dumps(receipt(j), indent=2) + "\n")
    return j


def block(job):
    op, ids = job
    torch.set_num_threads(1)
    env = cameras.camera_env(8)
    p.reset(env, 8, seeds()[ids[0]], 2)
    p.check(env.unwrapped._control_timestep == 0.05, "Unexpected step")
    lens = old.Lens(env.unwrapped, 90, -37)
    try:
        ctrl = press.Motion(press.system())
        return [capture(env, lens, ctrl, j, op) for j in ids]
    finally:
        lens.close()
        env.close()


def main(op, workers, start, stop):
    if op == "seal":
        p.check(not ROOT.exists(), "Study already started")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
    print(verify(), flush=True)
    if op in ("seal", "verify"):
        return
    jobs = list(range(N))[start:stop]
    p.check(bool(jobs) and workers > 0, "Empty work")
    tasks = [(op, jobs[i::workers]) for i in range(min(len(jobs), workers))]
    count = 0
    then = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(len(tasks)) as pool:
        for part in pool.imap_unordered(block, tasks):
            count += len(part)
            print(op, count, len(jobs), round(time.monotonic() - then, 2), flush=True)
    p.check(count == len(jobs), "Incomplete run")


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("seal", "verify", "capture", "replay"))
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--start", type=int, default=0)
    q.add_argument("--stop", type=int)
    main(**vars(q.parse_args()))
