"""Collect alternative reachable images after identical command histories.

The driver restarts by seed, never saving or restoring physics state.
Only rendered RGB, executed commands and the count of active controls
reach the dataset. Termination invalidates the entire matched set.
"""

import argparse
import hashlib
import json
import random
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import cv2
import gymnasium as gym
import numpy as np
import torch

from fiber import evaluate

from .omni_v12_cache import file_digest, save_json

OUT = Path("results/multimodal/omni_v12/comparison/sibling")
CACHE = Path("scratch/v12_sibling")
TASKS = ["pusht", "reacher", "tworoom", "cube"]
FIRST = 9815331
SPLITS = {"train": 1024, "development": 128, "reserved": 128}
WORKERS = 8
CHUNK = 16
H = 6


def read(p):
    return json.loads(p.read_text())


def tape(domain, split, i, d):
    assert 0 <= i < SPLITS[split] and d in range(1, 9)
    seed = FIRST + 100000 * TASKS.index(domain) + 10000 * list(SPLITS).index(split) + i
    rng = np.random.default_rng(seed)
    length = int(rng.choice([0, 1, 2], p=[0.25, 0.50, 0.25]))
    prefix = rng.uniform(-0.8, 0.8, (length, 1, 8)).astype(np.float32).repeat(4, 1)
    knots = rng.uniform(-1.0, 1.0, (2, 4, 8)).astype(np.float32)
    # Random sign-symmetric pairs. The second pair has a longer first
    # hold. All commands are generated before observing the simulator.
    paths = []
    for j, hold in enumerate([4, 12]):
        t = np.interp(np.arange(24), [0, hold - 1, hold + 3, 19, 23], [0.0, 0.0, 1.0, 2.0, 3.0])
        u = np.stack([np.interp(t, np.arange(4), v) for v in knots[j].T], 1).astype(np.float32)
        u = u.reshape(H, 4, 8)
        paths.extend((u, -u))
    paths = np.stack(paths)
    paths[:, :, :, d:] = 0
    prefix[:, :, d:] = 0
    return seed, prefix, paths


def reset(env, k):
    from stable_worldmodel import spaces

    random.seed(k)
    np.random.seed(k)
    # Control temporary samplers instantiated during stabilization as
    # well as environments whose reset does not forward its seed.
    orig = gym.spaces.Box.sample
    variation = spaces.reset_variation_space
    rng = np.random.default_rng(k)

    def sample(box, *a, **kw):
        box.seed(int(rng.integers(0, 2**31)))
        return orig(box, *a, **kw)

    def seed_space(variation_space, seed=None, options=None, default_variations=None):
        return variation(variation_space, k if seed is None else seed, options, default_variations)

    env.action_space.seed(k)
    gym.Env.reset(env, seed=k)
    with (
        patch.object(gym.spaces.Box, "sample", sample),
        patch.object(spaces, "reset_variation_space", seed_space),
    ):
        env.reset(seed=k)


def sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def collect(env, domain, split, i):
    d = env.action_space.shape[0]
    assert (env.action_space.low == -1).all() and (env.action_space.high == 1).all()
    seed, prefix, paths = tape(domain, split, i, d)
    doc = dict(
        seed=seed,
        i=i,
        axes=d,
        history=len(prefix),
        tape=sha(np.concatenate([prefix, paths.reshape(-1, 4, 8)])),
        steps=0,
        resets=0,
    )

    def move(u):
        for a in u:
            _, _, done, cut, _ = env.step(a[:d].astype(np.float64))
            doc["steps"] += 1
            if done or cut:
                return False
        return True

    def image():
        x = env.render().copy()
        assert x.shape == (224, 224, 3) and x.dtype == np.uint8
        return x

    def small(x):
        return cv2.resize(x, (112, 112), interpolation=cv2.INTER_LINEAR)

    matching = None
    yy = []
    doc["delta"] = 0
    doc["mean"] = 0.0
    for branch in paths:
        reset(env, seed)
        doc["resets"] += 1
        x = image()
        previous = x
        for u in prefix:
            if not move(u):
                return dict(**doc, reject="terminated"), None
            previous = x
            x = image()
        pair = np.stack([previous, x])
        if matching is None:
            matching = pair
        else:
            delta = np.abs(matching.astype(np.int16) - pair)
            doc["delta"] = max(doc["delta"], int(delta.max()))
            doc["mean"] = max(doc["mean"], float(delta.mean()))
            if doc["delta"] > 1 or doc["mean"] >= 0.01:
                return dict(**doc, reject="render"), None
        future = []
        for u in branch:
            if not move(u):
                return dict(**doc, reject="terminated"), None
            future.append(small(image()))
        yy.append(np.stack(future))
    history = np.stack([small(v) for v in matching])
    goals = np.stack(yy)
    last = prefix[-1] if len(prefix) else np.zeros((4, 8), np.float32)
    doc.update(
        context=sha(history), current=sha(history[1]), goals=sha(goals), endpoints=[sha(g[-1]) for g in goals]
    )
    return doc, dict(
        context=history,
        goals=goals,
        previous=last,
        commands=paths,
        visible=np.float32(bool(len(prefix))),
        axes=d,
        index=i,
    )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, choices=range(WORKERS), required=True)
    w = parser.parse_args().worker
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    plan = OUT / f"plan_{w}.json"
    meta = dict(
        code=file_digest(Path(__file__)),
        sim=file_digest(Path(evaluate.__file__)),
        versions={k: version(k) for k in ("gymnasium", "mujoco", "stable-worldmodel")},
        domains=TASKS,
        splits=SPLITS,
        chunk=CHUNK,
        workers=WORKERS,
        seed=FIRST,
        criterion="Every source has four branches from identical prior commands. Each branch lasts 24 commands with six RGB observations after the common history. Stop on termination. Drop a whole group for early termination or inconsistent prior images, tolerance one intensity count and mean under .01. Check for duplicated contexts across splits before fitting. Separate interaction training, never count results here as offline-only or public benchmark scores. No simulator or task information passed to any model.",
    )
    if plan.exists():
        assert read(plan) == meta
    else:
        save_json(plan, meta)
    lock = file_digest(plan)
    print("sealed", w, lock, flush=True)
    for domain in TASKS:
        env = evaluate.make_env(domain)
        tic = time.monotonic()
        try:
            for split, n in SPLITS.items():
                for lo in range(w * CHUNK, n, CHUNK * WORKERS):
                    assert lo + CHUNK <= n
                    key = f"{domain}_{split}_{lo:04}"
                    path = OUT / (key + ".json")
                    dst = CACHE / (key + ".npz")
                    if path.exists():
                        record = read(path)
                        assert record["plan"] == lock and record["sha"] == file_digest(dst)
                        continue
                    assert not dst.exists()
                    ds = []
                    rows = []
                    for i in range(lo, lo + CHUNK):
                        event, row = collect(env, domain, split, i)
                        ds.append(event)
                        if row is not None:
                            rows.append(row)
                    bundle = {k: np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}
                    tmp = dst.with_suffix(".part.npz")
                    np.savez_compressed(tmp, **bundle)
                    tmp.rename(dst)
                    save_json(
                        path,
                        dict(
                            plan=lock,
                            domain=domain,
                            split=split,
                            lo=lo,
                            rows=ds,
                            sha=file_digest(dst),
                            size=dst.stat().st_size,
                        ),
                    )
                    print(w, key, len(rows), round(time.monotonic() - tic, 1), flush=True)
        finally:
            evaluate.close_env(env)


if __name__ == "__main__":
    run()
