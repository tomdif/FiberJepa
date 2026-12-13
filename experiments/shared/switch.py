"""Can the model distinguish paths when the total and final five commands agree?

Use the ordinary validation starts. Each comparison shares the initial image,
action sum and final five commands. The simulator supplies RGB evidence only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from fiber.shared.planner import project

from .data import BLOCK, SPAN, TASKS, check, pad
from .develop import starts
from .pairs import play, save

NEUTRAL = 568154
RESET = 216714
TESTS = ("flatten", "reverse", "swap", "bend")
FOLDER = Path("scratch/switch")
WIDTH = SPAN - BLOCK


def intervene(a, seed=NEUTRAL):
    original = torch.as_tensor(a, dtype=torch.float32).clamp(-1, 1)
    prefix, last = original[:, :WIDTH], original[:, WIDTH:]
    n, t, d = prefix.shape
    check(t == WIDTH and last.shape == (n, BLOCK, d), "Input commands")
    avg = prefix.mean(1, keepdim=True).expand_as(prefix)
    reversed_order = prefix.flip(1)
    exchange = prefix.roll(t // 2, dims=1)
    rng = np.random.default_rng(seed)
    theta = (np.arange(t) + 0.5) * np.pi / t
    freq = np.arange(1, 4)[:, None]
    impulse = (rng.normal(size=(n, d, 3)) @ (np.cos(freq * theta) / freq)).transpose(0, 2, 1)
    impulse = impulse / np.maximum(1e-6, np.abs(impulse).max((1, 2), keepdims=True))
    bent = project(
        prefix + torch.tensor(impulse * 0.5, dtype=torch.float32), prefix.sum(1, keepdim=True)
    )
    first = torch.stack((prefix, avg, reversed_order, exchange, bent), 1)
    routes = torch.cat((first, last[:, None].expand(-1, len(TESTS) + 1, -1, -1)), 2)
    summed = routes.double().sum(2)
    check((summed - summed[:, :1]).abs().max().item() < 3e-5, "Changed endpoint")
    check(routes.abs().max().item() <= 1 and torch.isfinite(routes).all(), "Action limits")
    return routes.numpy()


def gather(env, db, cases):
    u = intervene(db.act[cases[:, None] + np.arange(SPAN)])
    rgb, jitter = [], []
    for i, row in enumerate(cases):
        plays = [play(env, db, row, RESET + i, commands) for commands in u[i]]
        initial = plays[0][0]
        check(all(np.array_equal(start, initial) for start, _ in plays), "Reset change")
        frames = np.stack([x for _, x in plays])
        err = abs(frames[:, 0].astype(np.int16) - frames[0, 0])
        mx, mae = int(err.max()), float(err.mean((1, 2, 3)).max())
        check(mx <= 2 and mae < 0.03, "Image reset mismatch")
        rgb.append(frames)
        jitter.append([mx, mae])
    return dict(
        episode=db.episodes.ep[cases],
        row=cases,
        start=db.episodes.st[cases],
        rgb=np.stack(rgb),
        commands=pad(u),
        jitter=np.asarray(jitter, dtype=np.float32),
    )


def collect(tasks, dest, smoke):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    check(not smoke or dest != FOLDER, "Use scratch")
    dest.mkdir(exist_ok=True, parents=True)
    for task in tasks:
        path = dest / f"{task}.npz"
        check(not path.exists(), "Existing panel")
        with Archive(task) as db:
            cases = starts(db, n=2 if smoke else 64)
            env = make_env(task)
            try:
                pack = gather(env, db, cases)
            finally:
                close_env(env)
        save(path, pack)
        end = pack["rgb"][:, :, -1]
        change = abs(end[:, 1:].astype(np.int16) - end[:, :1]).mean((2, 3, 4))
        print(
            task, len(cases), "means", change.mean(0), "unchanged", (change == 0).sum(0), flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest", type=Path, default=FOLDER)
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    cli.add_argument("--smoke", action="store_true")
    collect(**vars(cli.parse_args()))
