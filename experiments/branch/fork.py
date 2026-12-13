"""Training-only source of paired continuations in PAARBench's own environment.

The controller never gets this interface. It is a CPU trajectory collector.
Only rendering and reward evaluation are skipped. We compare all seven
coordinates after every command of a subsample with the original step().
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from multiprocessing import get_context

import numpy as np

from experiments.paarbench.arena import SHAPES


def initialize():
    import pymunk
    from env.pusht.pusht_wrapper import PushTWrapper

    global worlds
    if pymunk.version != "6.8.0":
        raise ValueError("Rerun parity checks for this physics build")
    worlds = []
    for label in SHAPES[:4]:
        world = PushTWrapper(with_velocity=True, with_target=True)
        world.update_env(dict(shape=label))
        assert world.relative and world.k_p == 100 and world.k_v == 20
        assert world.block_cog is None and world.damping is None
        worlds.append(world)


def attempt(job):
    label, start, actions, verify = job
    w = worlds[label]
    w._setup()
    w._set_state(start.copy())
    original = w._get_obs()
    outcomes = [original]
    dt = 1.0 / w.sim_hz
    moved = actions * w.action_scale
    for vec in moved:
        w.n_contact_points = 0
        anchor = w.agent.position + vec
        for _ in range(w.sim_hz // w.control_hz):
            speed = w.agent.velocity
            acceleration = (anchor - w.agent.position) * w.k_p - speed * w.k_v
            w.agent.velocity = speed + acceleration * dt
            w.space.step(dt)
        outcomes.append(w._get_obs())
    if verify:
        _, before = w.prepare(928780, start.copy())
        if not np.array_equal(before, original):
            raise ValueError("Reset mismatch")
        for u, expected in zip(actions, outcomes[1:]):
            _, _, _, info = w.step(u.copy())
            if not np.array_equal(info["state"], expected):
                raise ValueError(("Motion mismatch", info["state"], expected))
    return np.stack(outcomes)


def collect(pool, packed, horizon, rate):
    jobs = []
    for i, r in enumerate(packed):
        label = int(r[0])
        if label not in range(4) or label != r[0]:
            raise ValueError("Only the four training shapes")
        jobs.append((label, r[1:8], r[8:].reshape(horizon, 2), i % rate == 0))
    return np.stack(pool.map(attempt, jobs, chunksize=max(1, min(16, len(jobs) // 32))))


def serve(n):
    stream = sys.stdin.buffer
    with get_context("fork").Pool(n, initializer=initialize) as pool:
        while True:
            header = stream.read(12)
            if not header:
                break
            count, horizon, stride = struct.unpack("<III", header)
            if not (0 < count <= 65536 and horizon <= 10 and stride >= 1):
                raise ValueError("Input dimensions")
            cols = 8 + 2 * horizon
            raw = np.frombuffer(stream.read(count * cols * 4), "<f4").reshape(count, cols)
            if not np.isfinite(raw).all() or (np.abs(raw[:, 8:]) > 1).any():
                raise ValueError("Invalid command")
            states = collect(pool, raw, horizon, stride)
            sys.stdout.buffer.write(states.astype("<f4", copy=False).tobytes())
            sys.stdout.flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--check", type=int, default=0)
    options = cli.parse_args()
    if options.workers < 1 or not os.environ.get("PYGAME_HIDE_SUPPORT_PROMPT"):
        raise ValueError("Run with the benchmark environment")
    # Import before spawning the CPU workers. No CUDA calls.
    initialize()
    if options.check:
        rng = np.random.default_rng(989)
        rows = rng.uniform(-1, 1, (options.check, 28)).astype("f")
        rows[:, 0] = np.arange(len(rows)) % 4
        rows[:, 1:8] = [195, 185, 260, 220, 0.43, 0, 0]
        rows[:, 8:12] = [0.92, 0.51, 0.8, 0.2]
        with get_context("fork").Pool(options.workers, initializer=initialize) as pool:
            for rate in (1, 1024):
                start = time.perf_counter()
                y = collect(pool, rows, 10, rate)
                print(
                    "Replay stride",
                    rate,
                    "shape",
                    y.shape,
                    "seconds",
                    round(time.perf_counter() - start, 3),
                    flush=True,
                )
    else:
        serve(options.workers)
