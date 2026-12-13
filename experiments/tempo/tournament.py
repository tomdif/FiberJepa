"""Gather independent, repeated RGB practice on long and short approaches.

Each lane sees eight attempts at the same puzzle. No state or score is
recorded from the simulator. The policy's frame measurements, proposed
sequences and issued commands are enough to estimate relative arrival times.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.contour.play import outline
from experiments.replication.design import CORNERS, tasks
from experiments.transfer.design import Camera
from experiments.transfer.records import read, require, sha, write
from fiber.tempo.controller import TempoPolicy

from .curriculum import difficulty

SEED = 753214609
GROUPS, TRAIN = 1024, 960
LANES, REPEATS = 24, 8
BATCH = LANES * REPEATS
STEPS, CHOICES, H = 21, 16, 14
FOLDER = Path("data/tempo/tournament")
FILES = ("aimed_0.pt", "school/tempo_inverse_0.pt", "school/tempo_time_0.pt")


def scene(j):
    rng = np.random.default_rng([SEED, j])
    body = outline(rng)
    while True:
        roll, tilt = rng.uniform((4.0, 7.0), (31.0, 31.0)) * rng.choice([-1, 1], size=2)
        view = Camera(
            float(roll),
            float(rng.uniform(0, 180)),
            float(tilt),
            float(rng.uniform(1230, 2250)),
            float(rng.uniform(0.62, 0.91)),
            float(rng.uniform(-12.0, 12.0)),
            float(rng.uniform(-12.0, 12.0)),
        )
        xy = view.project(CORNERS)
        if xy.min() >= 10 and xy.max() <= 501:
            break
    pool = np.concatenate([tasks(rng, body) for _ in range(5)])
    # Six ordinary examples, then emphasize the near-deadline band.
    # Difficulty is only a sampling rule on independent practice resets.
    rest = pool[6:]
    delta = np.abs(difficulty(rest) - rng.uniform(560, 675)) + rng.exponential(28, len(rest))
    keep = delta.argsort(kind="stable")[: LANES - 6]
    cases = np.concatenate([pool[:6], rest[keep]])
    return body, view, cases, int(rng.integers(1, 2**31))


def schedule(device):
    order = torch.tensor([0, 0, 0, 0, 1, 3, 4, 7], device=device)
    more = torch.tensor([0, 0, 0, 0, 0, 0, 2, 5], device=device)
    return torch.cat((order[None], more.expand(2, -1), more.new_zeros(STEPS - 3, REPEATS))).repeat(
        1, LANES
    )


class Take:
    """Execute a selected surviving proposal and keep the complete warm start."""

    def __init__(self, base, order):
        self.base = base
        self.order = order
        self.batch = torch.arange(BATCH, device=order.device)

    def solve(self, *args):
        paths, score = self.base.solve(*args)
        self.proposed = paths[self.batch, self.order[self.time]]
        # The policy copies the tail of all eight surviving plans into
        # warm. Swap positions rather than overwriting the original best.
        other = self.order[self.time]
        paths[self.batch, other] = paths[:, 0].clone()
        paths[:, 0] = self.proposed
        return paths, score


def verify(data):
    for k, shape in (
        ("code", (STEPS + 1, 6)),
        ("goal", (6,)),
        ("boxes", (8,)),
        ("action", (STEPS, 2)),
        ("proposal", (CHOICES, H, 2)),
    ):
        part = data[k]
        require(part.shape == (BATCH, *shape) and np.isfinite(part).all(), k)
        if k in ("action", "proposal"):
            require(np.abs(part).max() <= 1, "Out-of-bounds command")
    for part in (data["code"][:, 0], data["goal"], data["boxes"]):
        require(np.array_equal(part, part[::REPEATS].repeat(REPEATS, 0)), "Unpaired inputs")
    d = np.linalg.norm(data["code"][:, :CHOICES, 2:4] - data["goal"][:, None, 2:4], axis=2)
    active = d > 8.26
    require(
        np.array_equal(
            data["action"][:, :CHOICES][active].astype(np.float16),
            data["proposal"][:, :, 0][active],
        ),
        "Wrong proposal",
    )


@torch.no_grad()
def rollout(policy, body, camera, cases, rng):
    from experiments.transfer.scene import Renderer, Simulator

    batch = cases.repeat(REPEATS, 0)
    sim = Simulator(body, BATCH, "cuda")
    eye = Renderer(body, camera, "cuda")
    pg, _, qg = sim.scene(batch[:, 1])
    p, v, q = sim.scene(batch[:, 0])
    torch.manual_seed(rng)
    policy.reset(eye.render(pg, qg))
    states, paths, moves = [], [], []
    for t in range(STEPS):
        policy.entry = 16 if t < 16 else 21
        policy.solver.time = t
        u = policy.act(eye.render(p, q))
        states.append(policy.xyz[:, :6])
        moves.append(u)
        if t < CHOICES:
            paths.append(policy.solver.proposed.half())
        p, v, q = sim.step(p, v, q, u)
    states.append(policy.sensor(policy.board(eye.render(p, q))))
    return dict(
        code=torch.stack(states, 1).cpu().numpy(),
        action=torch.stack(moves, 1).cpu().numpy(),
        goal=policy.goal.cpu().numpy(),
        boxes=policy.geometry[:, 2:10].cpu().numpy(),
        proposal=torch.stack(paths, 1).cpu().numpy(),
    )


def settings():
    return dict(
        teacher={key: sha(Path("models") / key) for key in FILES},
        collection=sha(__file__),
        seed=SEED,
        groups=GROUPS,
        train=TRAIN,
        steps=STEPS,
        repeats=REPEATS,
        batch=BATCH,
    )


def collect(directory, limit, verify_only):
    torch.set_num_threads(2)
    directory.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    policy = None
    meta = directory / "settings.json"
    if not meta.exists():
        require(not verify_only and not any(directory.iterdir()), "Expected empty directory")
        write(meta, settings())
    require(read(meta) == settings(), "Changed configuration")
    entries = []
    for j in range(limit):
        body, camera, cases, rng = scene(j)
        path = directory / f"set{j:04d}.npz"
        if not path.exists():
            require(not verify_only, "Missing practice")
            if policy is None:
                policy = TempoPolicy(BATCH, "cuda")
                policy.solver = Take(policy.solver, schedule("cuda"))
            record = rollout(policy, body, camera, cases, rng)
            verify(record)
            with path.with_suffix(".part").open("xb") as f:
                np.savez_compressed(f, **record)
            path.with_suffix(".part").replace(path)
        with np.load(path, allow_pickle=False) as pack:
            verify(dict(pack))
        entries.append(
            dict(
                index=j,
                body=asdict(body),
                camera=asdict(camera),
                train=j < TRAIN,
                cases=hashlib.sha256(cases.tobytes()).hexdigest(),
                rng=rng,
                digest=sha(path),
            )
        )
        if j < 3 or (j + 1) % 20 == 0:
            print(j + 1, round(time.monotonic() - start, 2), flush=True)
    if limit == GROUPS:
        index = directory / "practice.json"
        if not index.exists():
            require(not verify_only, "Missing manifest")
            write(index, entries)
        require(read(index) == entries, "Changed data")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=FOLDER)
    cli.add_argument("--limit", type=int, default=GROUPS, choices=range(1, GROUPS + 1), metavar="N")
    cli.add_argument("--verify-only", action="store_true")
    collect(**vars(cli.parse_args()))
