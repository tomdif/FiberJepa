"""One round of policy improvement on independently generated practice.

Use a frozen RGB policy to prepare each shard. Keep the action history and
visual estimates. No hidden poses, replay grades or simulator contact values
are recorded as training targets. Two shards cover a random sample. The
middle shard includes extra long trips, turns and near-edge resets.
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
from experiments.replication.design import CORNERS, COUNT, tasks
from experiments.transfer.design import Camera, wrap
from experiments.transfer.records import read, require, sha, write
from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed

from .guided import Guided
from .practice import BATCH, GROUPS, ROOT, STEPS, TRAIN, check, fingerprint

SHARDS = {"round1": 829133953, "edge": 495748319, "round2": 522813065}
OPTIONS = ("via", "branch", "side", "flow", "value", "boost")
TEACHER = ["saturated", "tempo_time", "tempo_inverse"]
SOURCES = [
    Path("experiments/tempo") / f"{stem}.py"
    for stem in ("curriculum", "practice", "guided", "planner", "search")
] + [Path("fiber/tempo") / f"{stem}.py" for stem in ("features", "model")]


def difficulty(rows):
    """Geometry used only to sample resets before rendering any observations."""
    start, final = np.moveaxis(rows.astype(float), 1, 0)
    d = final[:, 2:4] - start[:, 2:4]
    approach = (
        start[:, :2]
        - start[:, 2:4]
        + 52.0 * d / np.maximum(1.0, np.linalg.norm(d, axis=1, keepdims=True))
    )
    travel = np.abs(d).max(1) + np.abs(approach).max(1)
    turn = np.abs(wrap(final[:, 4] - start[:, 4]))
    edge = np.abs(start[:, 2:4] - 255.5).max(1)
    return travel + 38.0 * turn + 1.5 * np.maximum(edge - 115, 0)


def scenes(shard, count=GROUPS):
    rng = np.random.Generator(np.random.PCG64(SHARDS[shard]))
    for _ in range(count):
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
        k = BATCH // COUNT
        multiplier = 3 if shard == "edge" else 1
        table = np.concatenate([tasks(rng, body) for _ in range(k * multiplier)])
        if multiplier > 1:
            # One block of unfiltered samples, two blocks from the hard tail.
            rest = table[COUNT:]
            take = np.argsort(-difficulty(rest), kind="stable")[: BATCH - COUNT]
            table = np.concatenate((table[:COUNT], rest[take]))
        yield body, cam, table, int(rng.integers(1, 2**31))


def setting(shard):
    return dict(
        draw=SHARDS[shard],
        models={name: sha(f"models/{name}_0.pt") for name in TEACHER},
        options=list(OPTIONS),
        files={str(f): sha(f) for f in SOURCES},
        groups=GROUPS,
        training_groups=TRAIN,
        batch=BATCH,
        steps=STEPS,
    )


def record(i, body, cam, table, rng, pack):
    check(pack)
    return dict(
        group=i,
        train=i < TRAIN,
        body=asdict(body),
        camera=asdict(cam),
        rng=rng,
        starts=hashlib.sha256(table.tobytes()).hexdigest(),
        digest=fingerprint(pack),
    )


def sample(policy, body, cam, table, rng):
    from experiments.transfer.scene import Renderer, Simulator

    sim = Simulator(body, BATCH, "cuda")
    eyes = Renderer(body, cam, "cuda")
    pg, _, qg = sim.scene(table[:, 1])
    p, v, q = sim.scene(table[:, 0])
    torch.manual_seed(rng)
    policy.reset(eyes.render(pg, qg))
    z, a = [], []
    for t in range(STEPS):
        # After the deadline continue to teach the value of recovery moves.
        policy.entry = 16 if t < 16 else t + 10
        u = policy.act(eyes.render(p, q))
        z.append(policy.xyz[:, :6])
        a.append(u)
        p, v, q = sim.step(p, v, q, u)
    z.append(policy.sensor(policy.board(eyes.render(p, q))))
    return dict(
        code=torch.stack(z, 1).cpu().numpy(),
        action=torch.stack(a, 1).cpu().numpy(),
        goal=policy.goal.cpu().numpy(),
        boxes=policy.geometry[:, 2:10].cpu().numpy(),
    )


@torch.no_grad()
def run(shards):
    torch.set_num_threads(2)
    policy = ContourPolicy(BATCH, "cuda", "models/saturated_0.pt", rectify=True, graph=False)
    policy.search = Guided(policy.model, OPTIONS, "fiber", 0)
    policy.solver = Packed(policy.search, BATCH, True)
    for shard in shards:
        tic = time.monotonic()
        folder = ROOT.parent / shard
        folder.mkdir(parents=True, exist_ok=True)
        spec = setting(shard)
        config = folder / "settings.json"
        if config.exists():
            require(read(config) == spec, "Teacher or settings changed")
        else:
            require(not any(folder.glob("*.npz")), "Unregistered records")
            write(config, spec)
        info = []
        for j, scene in enumerate(scenes(shard)):
            name = folder / f"group{j:03d}.npz"
            if name.exists():
                with np.load(name, allow_pickle=False) as data:
                    pack = dict(data)
            else:
                pack = sample(policy, *scene)
                check(pack)
                temp = name.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez_compressed(f, **pack)
                temp.replace(name)
            info.append(record(j, *scene, pack))
            if not j or not (j + 1) % 8:
                print(shard, j + 1, round(time.monotonic() - tic, 1), flush=True)
        manifest = folder / "practice.json"
        meta = dict(settings=spec, entries=info)
        if manifest.exists():
            require(read(manifest) == meta, "Practice data changed")
        else:
            write(manifest, meta)
        print(shard, "complete", sha(manifest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", choices=list(SHARDS), nargs="+")
    run(**vars(p.parse_args()))
