"""Collect matched routes with the same summed action, in training episodes only.

Every training pair starts twice from a common reset. No success flag, pose,
contact, force or environment identifier is available as a model input or
training target. Files on disk are kept separate by source for split checks.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from fiber.shared.interface import images
from fiber.shared.planner import project

from .data import BLOCK, DIM, PAST, SIDE, SPAN, TASKS, check, pad, rows_for
from .partition import training

GROUP = 32
GROUPS = 256
FOLDER = Path("scratch/pairs")
ORDER = 18601638
RESET = 2861962
BENDS = 961914


def starts(task, ep):
    pool = training(task, ep)
    source, ids = rows_for(ep, pool)
    take = np.random.default_rng(ORDER).permutation(source[ids])[: GROUP * GROUPS]
    check(
        len(np.unique(take)) == GROUP * GROUPS and np.isin(ep.ep[take], pool).all(), "Training set"
    )
    check((ep.st[take] >= PAST).all() and (ep.left[take] >= SPAN).all(), "Window")
    return take


def vary(source, index):
    """A straight, reversed or randomly bent route on the same linear fiber."""
    n, t, d = source.shape
    check(t == SPAN and 0 < d <= DIM, "Dimensions")
    base = torch.as_tensor(source, dtype=torch.float32).clamp(-1, 1)
    rng = np.random.default_rng(BENDS + index)
    u = (np.arange(SPAN) + 0.5) * np.pi / SPAN
    freq = np.arange(1, 5, dtype=float)
    coeff = rng.normal(size=(n, d, len(freq))) / freq
    waves = (coeff @ np.cos(freq[:, None] * u)).transpose(0, 2, 1)
    peak = np.abs(waves).max((1, 2), keepdims=True).clip(1e-9)
    scale = np.exp(rng.uniform(np.log(0.06), np.log(0.8), size=(n, 1, 1)))
    trial = base + torch.tensor(waves * scale / peak, dtype=torch.float32)
    trial[::8] = base[::8].mean(1, keepdim=True)
    trial[1::8] = base[1::8].flip(1)
    other = project(trial, base.sum(-2, keepdim=True))
    check(float((base.sum(1) - other.sum(1)).abs().max()) < 3e-5, "Different endpoint")
    return torch.stack((base, other), dim=1).numpy()


def reset_check(env, task):
    """Only for checking equality of two simulator starts. Never exported."""
    if task == "reacher":
        data = env.env.physics.data
    elif task == "cube":
        data = env.data
    elif task == "pusht":
        return np.array(env._get_obs())
    else:
        return env.agent_position.detach().cpu().numpy().copy()
    return np.concatenate(
        [
            np.asarray(getattr(data, k)).ravel()
            for k in ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat")
        ]
    )


def play(env, db, offset, seed, moves):
    env.action_space.seed(int(seed))
    db.configure(env, int(offset), SPAN, int(seed))
    if db.task == "reacher":
        # Disable automatic episode resets after reaching an intermediate
        # reward threshold. This affects only training data collection.
        env.env.task.target_qpos = None
    if db.task == "cube":
        # The environment creates a new action space on each access. The two
        # random warm-up commands at reset can leave stale actuator values
        # after the archived joint positions and velocities have been set.
        # Clear them on both sides. The next step writes the chosen command.
        import mujoco

        env.data.ctrl[:] = 0.0
        env.data.qacc_warmstart[:] = 0.0
        mujoco.mj_forward(env.model, env.data)
    initial = reset_check(env, db.task)
    out = [env.render().copy()]
    for i, u in enumerate(moves):
        env.step(u.astype(np.float64))
        if (i + 1) % BLOCK == 0:
            out.append(env.render().copy())
    return initial, images(np.stack(out))


def gather(env, db, rows, g):
    live = rows[:, None] + np.arange(SPAN)
    original = db.act[live]
    commands = vary(original, g)
    past = pad(db.histories(rows))
    rgb = np.empty((len(rows), 1 + 2 * (SPAN // BLOCK), SIDE, SIDE, 3), dtype=np.uint8)
    jitter = np.zeros((len(rows), 2), dtype=np.float32)
    for i, r in enumerate(rows):
        seed = RESET + g * GROUP + i
        (x, a), (y, b) = [play(env, db, r, seed, u) for u in commands[i]]
        check(np.array_equal(x, y), f"Different initial state {g}/{i} {np.abs(x - y).max()}")
        noise = np.abs(a[0].astype(np.int16) - b[0])
        check(
            noise.max() <= 2 and noise.mean() < 0.03,
            f"Different initial image in pair {g}/{i} {noise.max()} {noise.mean()}",
        )
        jitter[i] = (noise.max(), noise.mean())
        rgb[i] = np.concatenate((a, b[1:]))
    return dict(rows=rows, commands=pad(commands), past=past, rgb=rgb, jitter=jitter)


def save(path, pack):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("xb") as fd:
        np.savez(fd, **pack)
    os.link(tmp, path)
    tmp.unlink()


def collect(tasks, dest, first, last, stride, smoke):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    check(0 <= first < last <= GROUPS and stride > 0, "Bounds")
    check(not smoke or dest != FOLDER, "Scratch run")
    for task in tasks:
        with Archive(task) as db:
            pool = starts(task, db.episodes)
            env = make_env(task)
            start = time.monotonic()
            try:
                for g in range(first, last, stride):
                    path = dest / task / f"pair{g:03d}.npz"
                    if path.exists():
                        continue
                    path.parent.mkdir(exist_ok=True, parents=True)
                    batch = pool[g * GROUP : (g + 1) * GROUP][: 4 if smoke else GROUP]
                    data = gather(env, db, batch, g)
                    save(path, data)
                    gap = abs(data["rgb"][:, 5].astype(np.int16) - data["rgb"][:, 10])
                    print(
                        task,
                        g + 1,
                        len(batch),
                        round(gap.mean(), 4),
                        round(time.monotonic() - start, 3),
                        flush=True,
                    )
            finally:
                close_env(env)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    cli.add_argument("--first", type=int, default=0)
    cli.add_argument("--last", type=int, default=GROUPS)
    cli.add_argument("--stride", type=int, default=1)
    cli.add_argument("--dest", type=Path, default=FOLDER)
    cli.add_argument("--smoke", action="store_true")
    collect(**vars(cli.parse_args()))
