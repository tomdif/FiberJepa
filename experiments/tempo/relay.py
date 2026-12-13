"""One round of policy improvement on independently generated practice.

Use a frozen RGB policy to prepare each shard. Keep the action history and
visual estimates. No hidden poses, replay grades or simulator contact values
are recorded as training targets. One shard is a random sample. Others
favor the low-slack portion of the distribution or the long tail.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.contour.play import outline
from experiments.replication.design import CORNERS, COUNT, tasks
from experiments.transfer.design import Camera
from experiments.transfer.records import read, require, sha, write
from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed

from .curriculum import SOURCES as PARENT
from .curriculum import difficulty, record, sample
from .drive import Drive
from .practice import BATCH, GROUPS, ROOT, STEPS, TRAIN, check

SHARDS = {"round3": 890187495, "sprint": 29130834, "stretch": 91370631}
OPTIONS = tuple("via-branch-side-flow-value-boost-early-strong-school-lots-through".split("-"))
TEACHER = ["aimed", "school/tempo_time", "school/tempo_inverse"]
SOURCES = [
    *PARENT,
    *(Path("experiments/tempo") / f"{stem}.py" for stem in ("relay", "drive", "racing")),
]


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
        multiplier = 1 if shard == "round3" else 4
        table = np.concatenate([tasks(rng, body) for _ in range(k * multiplier)])
        if multiplier > 1:
            # One block of unfiltered samples, two blocks from the hard tail.
            rest = table[COUNT:]
            score = difficulty(rest)
            if shard == "sprint":
                score = -np.abs(score - 629.0)
            take = np.argsort(-score, kind="stable")[: BATCH - COUNT]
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


@torch.no_grad()
def run(shards):
    torch.set_num_threads(2)
    policy = ContourPolicy(BATCH, "cuda", "models/aimed_0.pt", rectify=True, graph=False)
    policy.search = Drive(policy.model, OPTIONS, "fiber", 0)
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
