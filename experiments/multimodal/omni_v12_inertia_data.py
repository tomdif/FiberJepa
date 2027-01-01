"""Synthetic contact replay in varied shapes and materials for a transfer test.

Only the scene generator sets the physical properties and initialization.
The replay contains RGB images plus issued commands. L, plus, rotated controls
and the pillar are reserved for evaluation. No original task rollouts or
expert actions are used.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_contact_impulse import unit
from .omni_v12_cycle import ROOT, read

OUT = ROOT / "inertia"
CACHE = Path("scratch/v12_inertia_replay")
SHARDS = 8
COUNT = 640
LENGTH = 20


def begin(env, rng, seed):
    block = env.variation_space["block"]
    block["shape"].set_init_value(int(rng.choice([2, 2, 2, 3, 4, 5, 6])))
    block["scale"].set_init_value(np.float32(rng.uniform(27, 37)))
    env.reset(seed=seed)
    mass = float(rng.uniform(1.0, 5.5))
    env.block.mass = mass
    env.block.moment = mass * float(rng.uniform(1900, 4400))
    env.space.damping = (
        float(np.exp(rng.uniform(-0.92, -0.05))) if rng.random() < 0.72 else float(10 ** rng.uniform(-9, -2))
    )
    for q in env.block.shapes:
        q.friction = float(rng.uniform(0.015, 0.94))
    center = rng.uniform(142, 370, 2)
    heading = rng.uniform(-np.pi, np.pi)
    yaw = rng.uniform(-np.pi, np.pi)
    delta = np.array([np.cos(heading), np.sin(heading)])
    tip = center + delta * rng.uniform(56, 105)
    env._set_state(np.r_[tip, center, yaw, 0.0, 0.0])
    return env.render()


def behavior(x, rng):
    # A color contrast with the table fixes a rough bearing for collecting
    # contact transitions. The generated grey-blue block and blue tip have
    # different chromaticity, independently of shape or material.
    r, g, b = x.astype(float).transpose(2, 0, 1)

    def center(mask):
        y, x = np.where(mask)
        return np.array([x.mean(), y.mean()]) if len(x) > 4 else np.array([112.0, 112.0])

    agent = center((b - r > 92) & (b - g > 60))
    obj = center((b - r > 12) & (b - r < 75) & (g > 60) & (r > 60))
    d = unit(obj - agent)
    deviation = rng.normal(0.0, 0.26)
    v = np.cos(deviation) * d + np.sin(deviation) * np.array([-d[1], d[0]])
    a = rng.uniform(0.23, 1.05) * v
    actions = []
    end = int(rng.integers(3, 13))
    while len(actions) < LENGTH:
        actions.extend([a] * end)
        a = rng.uniform(-1, 1, 2) if rng.random() < 0.68 else np.zeros(2)
        end = int(rng.integers(2, 9))
    return np.clip(np.array(actions[:LENGTH]) + rng.normal(0, 0.05, (LENGTH, 2)), -1, 1).astype(np.float32)


def collect(worker):
    import cv2

    from fiber.evaluate import close_env, make_env

    cv2.setNumThreads(1)
    (OUT / "data").mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    env = make_env("pusht")
    tic = time.monotonic()
    try:
        for i in range(0, COUNT, 32):
            dest = CACHE / f"part_{worker}_{i:03}.npz"
            info = OUT / f"data/part_{worker}_{i:03}.json"
            if info.exists():
                assert read(info)["archive"] == file_digest(dest) and read(info)["source"] == file_digest(
                    Path(__file__)
                )
                continue
            images = []
            cmds = []
            seeds = list(range(92340000 + 1000 * worker + i, 92340000 + 1000 * worker + i + 32))
            for seed in seeds:
                rng = np.random.default_rng(seed)
                x = begin(env, rng, seed)
                actions = behavior(x, rng)
                frames = [x.copy()]
                for u in actions:
                    env.step(u.astype(float))
                    frames.append(env.render().copy())
                images.append(np.stack(frames))
                cmds.append(actions)
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as h:
                np.savez_compressed(h, images=np.stack(images), commands=np.stack(cmds))
            os.replace(tmp, dest)
            save_json(
                info,
                dict(
                    source=file_digest(Path(__file__)), seeds=seeds, steps=LENGTH, archive=file_digest(dest)
                ),
            )
            print(worker, i + 32, round(time.monotonic() - tic, 1), flush=True)
    finally:
        close_env(env)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, choices=range(SHARDS), required=True)
    collect(p.parse_args().worker)
