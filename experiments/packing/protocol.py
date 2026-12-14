"""Unmodified OGBench reset and scoring conventions, plus W0's released extensions."""

from __future__ import annotations

import random
from hashlib import sha256
from importlib import metadata
from pathlib import Path

import numpy as np

REV = "bc42ea1298456a30eeb7e9664aea786e4ac87869"
SOURCE = Path("artifacts/w0/source")
EXTENSIONS = {
    12: "b0f9498fba83fbd6dcc0962c1b6078a0689c8edf3215d286c1d88403f23d9269",
    16: "d0c07af75d985bd17402c844e12f437394e77f6ef17ca36457c2d9d567ff9981",
}
CAP = {2: 500, 4: 1000, 8: 1500, 12: 2500, 16: 3000}
NATIVE = {2: "double", 4: "quadruple", 8: "octuple"}
GROUPS = (42, 100, 2024, 1279456, 9347396, 4106720, 4105037, 6174731)
ROOT = Path("results/packing")
VERSIONS = {
    "ogbench": "1.2.2",
    "mujoco": "3.3.7",
    "dm-control": "1.0.34",
    "gymnasium": "1.2.3",
    "numpy": "2.2.6",
}


def check(value, msg):
    if not value:
        raise ValueError(msg)


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def key(*values):
    return sha256(b"".join(np.ascontiguousarray(a).tobytes() for a in values)).hexdigest()


def seed_for(group, task, index, split="evaluation"):
    """The published W0 means do not specify a per-episode random number stream."""
    check(task in range(1, 6) and index in range(10) and group in GROUPS, "Bad episode")
    check(split in ("development", "evaluation", "replication"), "Unknown split")
    salt = {"development": 602794, "evaluation": 860211, "replication": 414803}[split]
    return int(np.random.SeedSequence([salt, group, task, index]).generate_state(1)[0])


def make(n):
    import ogbench

    for k, v in VERSIONS.items():
        check(metadata.version(k) == v, "Version drift in " + k)
    if n in NATIVE:
        env = ogbench.make_env_and_datasets(
            "cube-" + NATIVE[n] + "-play-oraclerep-v0", env_only=True
        )
    else:
        for size, h in EXTENSIONS.items():
            check(digest(SOURCE / f"envs/cube{size}_env.py") == h, "Unexpected upstream extension")
        from artifacts.w0.source.envs import cube12_env, cube16_env

        for size, module in [(12, cube12_env), (16, cube16_env)]:
            check(digest(module.__file__) == EXTENSIONS[size], "Foreign extension import")
        build = {12: cube12_env.make_cube12_env, 16: cube16_env.make_cube16_env}[n]
        env = build(use_oracle_rep=True)
    check(env._max_episode_steps == CAP[n], "Wrong time limit")
    return env


def reset(env, n, seed, task):
    from unittest.mock import patch

    from gymnasium.utils import seeding

    # CubeEnv makes two fresh Box objects and samples one random action from
    # each to settle its goal. env.reset(seed=...) does not seed either Box.
    # Supply the two missing seeds. Leave the sampler, simulator and goals intact.
    original = seeding.np_random
    sequence = np.random.SeedSequence([seed, 205144]).generate_state(2)
    draws = []

    def fresh(seed=None):
        if seed is None:
            seed = int(sequence[len(draws)])
            draws.append(seed)
        return original(seed)

    np.random.seed(seed)
    random.seed(seed)
    with patch.object(seeding, "np_random", fresh):
        x, info = env.reset(seed=seed, options={"task_id": task})
    check(len(draws) == 2, "Unexpected number of implicit reset generators")
    g = info["goal"]
    check(x.shape == (19 + 9 * n,) and g.shape == (3 * n,), "Bad state or oracle goal")
    return x, g.reshape(n, 3).copy()


def positions(x):
    return x[19:].reshape(-1, 9)[:, :3]


def errors(x, g):
    return 0.1 * np.linalg.norm(positions(x) - g, axis=1)


def step(env, a):
    check(a.shape == (5,) and np.isfinite(a).all() and abs(a).max() <= 1, "Bad action")
    x, _, term, trunc, info = env.step(a)
    ok = bool(float(info["success"]) > 0.5)
    return x, ok, bool(ok or term or trunc)
