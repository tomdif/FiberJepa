"""Collect closed-loop practice on independent continuous outlines and cameras.

Only RGB-derived states, measurements from the goal, and sent commands are
retained. These trajectories teach an inverse proposal and a time estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.contour.play import outline
from experiments.replication.design import CORNERS, COUNT, tasks
from experiments.transfer.design import Camera
from experiments.transfer.records import read, require, sha, write
from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed

from .search import Subgoals

STEPS = 20
DRAW = 380374161
GROUPS = 320
TRAIN = 304
BATCH = 120
ROOT = Path("data/tempo/practice")
MODEL = Path("models/contour_0.pt")


def scenes():
    rng = np.random.Generator(np.random.PCG64(DRAW))
    for _ in range(GROUPS):
        body = outline(rng)
        while True:
            roll, tilt = rng.uniform((4.0, 7.0), (31.0, 31.0)) * rng.choice([-1, 1], size=2)
            cam = Camera(
                float(roll),
                float(rng.uniform(0, 180)),
                float(tilt),
                float(rng.uniform(1230, 2250)),
                float(rng.uniform(0.62, 0.91)),
                float(rng.uniform(-12.0, 12.0)),
                float(rng.uniform(-12.0, 12.0)),
            )
            xy = cam.project(CORNERS)
            if xy.min() >= 10 and xy.max() <= 501:
                break
        table = np.concatenate([tasks(rng, body) for _ in range(BATCH // COUNT)])
        yield body, cam, table, int(rng.integers(1, 2**31))


def fingerprint(pack):
    digest = hashlib.sha256()
    for k in ("code", "action", "goal", "boxes"):
        digest.update(np.ascontiguousarray(pack[k], dtype="<f4").tobytes())
    return digest.hexdigest()


def check(pack):
    schema = {
        "code": (BATCH, STEPS + 1, 6),
        "action": (BATCH, STEPS, 2),
        "goal": (BATCH, 6),
        "boxes": (BATCH, 8),
    }
    require(set(pack) == set(schema), "Practice fields")
    for k, dims in schema.items():
        require(pack[k].shape == dims and np.isfinite(pack[k]).all(), k)
    require(np.abs(pack["action"]).max() <= 1, "Invalid command")


@torch.no_grad()
def collect(folder=ROOT):
    from experiments.transfer.scene import Renderer, Simulator

    folder.mkdir(exist_ok=True, parents=True)
    tic = time.monotonic()
    policy = ContourPolicy(BATCH, "cuda", MODEL, rectify=True, graph=False)
    policy.search = Subgoals(policy.model, ("via", "branch"), "fiber")
    policy.solver = Packed(policy.search, BATCH, True)
    header = dict(
        draw=DRAW,
        model=sha(MODEL),
        policy=sha(Path(__file__).with_name("search.py")),
        collection=sha(Path(__file__)),
        groups=GROUPS,
        training_groups=TRAIN,
        batch=BATCH,
        steps=STEPS,
    )
    launch = folder / "settings.json"
    if launch.exists():
        require(read(launch) == header, "Practice configuration changed")
    else:
        require(not any(folder.glob("*.npz")), "Unregistered files")
        write(launch, header)
    meta = []
    for j, (body, cam, table, rng) in enumerate(scenes()):
        name = folder / f"group{j:03d}.npz"
        if name.exists():
            with np.load(name, allow_pickle=False) as f:
                pack = dict(f)
        else:
            sim = Simulator(body, BATCH, "cuda")
            eyes = Renderer(body, cam, "cuda")
            pg, _, qg = sim.scene(table[:, 1])
            p, v, q = sim.scene(table[:, 0])
            torch.manual_seed(rng)
            policy.reset(eyes.render(pg, qg))
            z, a = [], []
            policy.entry = 16
            for t in range(STEPS):
                # Continue seeking a goal after expiry so difficult examples
                # still teach useful short-range corrections.
                if t >= 16:
                    policy.entry = t + 6
                u = policy.act(eyes.render(p, q))
                z.append(policy.xyz[:, :6])
                a.append(u)
                p, v, q = sim.step(p, v, q, u)
            z.append(policy.sensor(policy.board(eyes.render(p, q))))
            pack = dict(
                code=torch.stack(z, 1).cpu().numpy(),
                action=torch.stack(a, 1).cpu().numpy(),
                goal=policy.goal.cpu().numpy(),
                boxes=policy.geometry[:, 2:10].cpu().numpy(),
            )
            check(pack)
            tmp = name.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **pack)
            tmp.replace(name)
        check(pack)
        meta.append(
            dict(
                group=j,
                train=j < TRAIN,
                body=asdict(body),
                camera=asdict(cam),
                rng=rng,
                starts=hashlib.sha256(table.tobytes()).hexdigest(),
                digest=fingerprint(pack),
            )
        )
        if j == 0 or (j + 1) % 8 == 0:
            print(j + 1, "groups", round(time.monotonic() - tic, 2), "s", flush=True)
    record = dict(settings=header, entries=meta)
    manifest = folder / "practice.json"
    if manifest.exists():
        require(json.loads(manifest.read_text()) == record, "Different practice data")
    else:
        write(manifest, record)
    print("Complete", sha(manifest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    collect(**vars(p.parse_args()))
