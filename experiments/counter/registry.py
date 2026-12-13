"""Bind the alternative-path experiment to the released code, data and models."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.transfer.records import read, require, sha, write

from .analysis import BUNDLES, DOC, DRAWS, NAMES, PRIMARY, SEED
from .cache import BASE, SPLITS, TEACHER, TIMES
from .effect import TREATMENTS
from .fit import FITS, OUT, STEPS, restore
from .model import ARMS

TARGET = DOC / "lock.json"
ARCHIVES = (
    "tempo-models",
    "slip-fits",
    "tempo-tournament",
    "slip-practice",
    "counter-models",
    "counter-sectors",
    "counter-dev",
)
FILES = [
    *[
        Path("experiments/counter") / (s + ".py")
        for s in (
            "collect",
            "meter",
            "model",
            "data",
            "fit",
            "cache",
            "effect",
            "replay",
            "score",
            "analysis",
            "registry",
        )
    ],
    *[
        Path("experiments/slip") / (s + ".py")
        for s in ("model", "data", "fit", "meter", "collect", "probe", "swap")
    ],
    *[
        Path(s)
        for s in (
            "fiber/pro/model.py",
            "fiber/contour/model.py",
            "fiber/contour/controller.py",
            "experiments/transfer/design.py",
            "experiments/transfer/records.py",
            "experiments/tempo/swivel.py",
            "experiments/tempo/tournament.py",
        )
    ],
    *[DOC / f for f in ("development.csv", "development.json", "protocol.md")],
    *[BUNDLES / f"{a}.json" for a in ARCHIVES],
]


def record(weights=False):
    digests = {str(file): sha(file) for file in FILES}
    manifest = {
        k: v["sha256"]
        for tag in ARCHIVES
        for k, v in read(BUNDLES / f"{tag}.json")["files"].items()
    }
    models = {str(p): manifest[str(p)] for p in (TEACHER, BASE)}
    for arm in (*ARMS, *TREATMENTS):
        source = "effect" if arm in TREATMENTS else "fit"
        for s in FITS:
            name = OUT / f"{arm}_{s}.pt"
            models[str(name)] = manifest[str(name)]
            if weights:
                require(sha(name) == manifest[str(name)], "Fit digest")
                net = restore(OUT, arm, s, "cpu")
                item = torch.load(name, map_location="cpu", weights_only=True)
                require(
                    item["teacher"] == models[str(TEACHER)] and item["visual"] == models[str(BASE)],
                    "Backbone",
                )
                require(
                    item["fit"] == digests[f"experiments/counter/{source}.py"]
                    and item["model_source"] == digests["experiments/counter/model.py"],
                    "Fitting code",
                )
                require(
                    item["params"] == sum(p.numel() for p in net.parameters()) == 297194, "Count"
                )
                if arm in ARMS and ARMS[arm][2] != "none":
                    require(item["sector"] == manifest["data/sector/index.json"], "Training labels")
    if weights:
        for p in (TEACHER, BASE):
            require(sha(p) == manifest[str(p)], "Different backbone")
        for p in (
            "data/slip/index.json",
            "data/sector/index.json",
            "data/tempo/tournament/practice.json",
        ):
            require(sha(p) == manifest[p], "Different source index")
    return dict(
        files=digests,
        models=models,
        groups={k: list(v) for k, v in SPLITS.items()},
        arms=list(NAMES),
        fits=list(FITS),
        updates=STEPS,
        horizons=list(TIMES),
        primary=[list(v) for v in PRIMARY],
        pcg64=SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", action="store_true")
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    data = record(args.weights or args.freeze)
    if args.freeze:
        write(TARGET, data)
    require(read(TARGET) == data, "Study changed")
    print("Registered 30 matched fits", sha(TARGET))
