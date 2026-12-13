"""Verify the exact ancestry of each checkpoint used in the comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.contour.play import calibrate, pool
from experiments.transfer.design import SEEDS
from experiments.transfer.records import read, require, sha
from fiber.contour.controller import checkpoint_model
from fiber.tempo.model import load

from .curriculum import SHARDS, setting
from .design import index
from .learn import pool as practice_pool
from .play import DRAW
from .practice import DRAW as PRACTICE
from .practice import ROOT


def checkpoint(path, expected, row):
    pack = torch.load(path, map_location="cpu", weights_only=True)
    for field, value in expected.items():
        require(pack[field] == value, f"Different {field} in {path}")
    require(pack["step"] + 1 == pack["steps"], "Checkpoint is not final")
    require(all(torch.isfinite(t).all() for t in pack["model"].values()), "Nonfinite parameters")
    row[str(path)] = dict(**expected, sha256=sha(path))
    return pack


def verify_data(deep):
    play = Path("data/contour/saturated/play.json")
    h = read(play)
    require(
        h["draw"] == DRAW and h["phase_lock"] and h["collection"] == "saturated",
        "Play distribution",
    )
    if deep:
        states, actions, *_ = pool("cpu", "saturated")
        model = checkpoint_model("models/saturated_0.pt", "cpu")
        require(
            np.array_equal(calibrate(states, actions), model.kernel[:3].numpy()), "Free response"
        )
        del states, actions
    sources = dict(saturated=sha(play))
    for shard in ["practice", *SHARDS]:
        folder = ROOT.parent / shard
        spec = read(folder / "settings.json")
        manifest = read(folder / "practice.json")
        require(manifest["settings"] == spec, "Manifest")
        if shard == "practice":
            require(
                spec["model"] == sha("models/contour_0.pt") and spec["draw"] == PRACTICE, "Teacher"
            )
            require(
                spec["collection"] == sha("experiments/tempo/practice.py")
                and spec["policy"] == sha("experiments/tempo/search.py"),
                "Teacher code",
            )
        else:
            require(spec == setting(shard), "Practice policy has changed")
        if deep:
            practice_pool(folder, "cpu")
        sources[shard] = sha(folder / "practice.json")
    return sources


def verify_models(deep=False):
    data = verify_data(deep)
    row = {}
    kernels = []
    for seed in SEEDS:
        for name in ["saturated", "nocode"]:
            path = Path("models") / f"{name}_{seed}.pt"
            checkpoint(
                path,
                dict(
                    seed=seed,
                    match=name == "saturated",
                    steps=20000,
                    size=1536,
                    lr=0.0018,
                    mixed="saturated",
                    data=data["saturated"],
                ),
                row,
            )
            kernels.append(checkpoint_model(path, "cpu").kernel)
        for kind, n, lr in (("time", 9200, 0.0017), ("inverse", 24000, 0.0013)):
            path = Path("models/school") / f"tempo_{kind}_{seed}.pt"
            checkpoint(
                path,
                dict(
                    seed=seed,
                    kind=kind,
                    steps=n,
                    batch=2048,
                    lr=lr,
                    config=dict(features=52),
                    data={k: data[k] for k in SHARDS},
                ),
                row,
            )
            net = load(path, "cpu")
            require(
                sum(t.numel() for t in net.parameters())
                == {"time": 166896, "inverse": 690716}[kind],
                "Size",
            )
        for name, weight in (("aimed", 0.65), ("refit", 0.0), ("poseonly", 0.0)):
            path = Path("models") / f"{name}_{seed}.pt"
            base = "nocode" if name == "poseonly" else "saturated"
            meta = dict(
                seed=seed,
                weight=weight,
                lr=0.00048,
                steps=8000,
                batch=1536,
                data=data,
                base=sha(f"models/{base}_{seed}.pt"),
                clock=sha(f"models/school/tempo_time_{seed}.pt"),
            )
            pack = checkpoint(path, meta, row)
            require(
                pack.get("matching", True) == (name != "poseonly"), "Different training objective"
            )
            model = checkpoint_model(path, "cpu")
            kernels.append(model.kernel)
            require(sum(t.numel() for t in model.parameters()) == 80741, "Predictor size")
    require(all(torch.equal(k, kernels[0]) for k in kernels), "Free response changed")
    return dict(data=data, models=row)


def verify(deep=False):
    from experiments.contour.run import verify as parent

    from .design import PARENT

    frozen = read(PARENT)
    frozen.pop("utc")
    require(parent() == frozen, "Earlier models or simulator changed")
    return dict(**index(), **verify_models(deep))
