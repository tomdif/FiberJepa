"""Fit three frozen board specialists, then check the direct network on fresh L3 tasks."""

from __future__ import annotations

import argparse
import fcntl
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from . import omni_v12_grid_compile as g

FITS = (3072, 3073, 3074)
PANELS = {"fresh": (1037127, 500), "standard": (0, 50), "previous": (500, 500)}


def read(p):
    return json.loads(p.read_text())


def reload(path):
    if g.sha(path / "weights.pt") != read(path / "training.json")["weights"]:
        raise ValueError("wrong weights")
    w = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
    model = nn.Sequential(
        nn.Linear(24, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, len(w["actions"]))
    )
    model.load_state_dict(w["student"])
    return {
        k: g.Direct(
            w["appearances"].numpy(),
            w["actions"].numpy(),
            model.eval() if k == "student" else w[k + "_table"].numpy(),
            k,
        )
        for k in ("student", "coupled", "independent")
    }


def lock(p, protocol):
    if p.exists() and read(p) != protocol:
        raise ValueError(f"changed protocol {p}")
    if not p.exists():
        g.save(protocol, p)


def run(a):
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    guard = (a.out / ".lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = dict(
        panels={k: list(v) for k, v in PANELS.items()},
        fits=list(FITS),
        primary="fresh mean success of direct student at 25 steps, p95 < 10ms CPU batch one",
        source=g.sha(Path(g.__file__)),
        runner=g.sha(Path(__file__)),
        dataset=g.sha(a.root / "data_grid9/grid9-l3-push/grid_l3.h5"),
        env=g.sha(a.root / "cleanjepa/worlds/grid9.py"),
        planning=g.sha(a.root / "cleanjepa/worlds/planning.py"),
        clean=subprocess.check_output(["git", "-C", str(a.root), "rev-parse", "HEAD"], text=True).strip(),
    )
    lock(a.out / "protocol.json", cfg)
    print("Registered", time.time(), g.sha(a.out / "protocol.json"), flush=True)
    models = {}
    for fit in FITS:
        path = a.out / f"s{fit}"
        if not (path / "training.json").exists():
            g.run(
                SimpleNamespace(
                    out=path, root=a.root, fit=fit, panel=81000, count=150, device="cpu", steps=3200
                )
            )
        report = read(path / "training.json")
        if report["source"] != cfg["source"] or report["data"] != cfg["dataset"] or report["fit"] != fit:
            raise ValueError("wrong training receipt")
        models[str(fit)] = report["weights"]
    lock(a.out / "weights.json", models)
    for k, (seed, n) in PANELS.items():
        anchor = None
        for fit in FITS:
            path = a.out / f"s{fit}"
            file = path / (k + ".json")
            if not file.exists():
                scores = g.evaluate(reload(path), a.root, n, seed)
                g.save(scores, file)
            scores = read(file)
            for method, stats in scores.items():
                if anchor is not None and stats["panel"] != anchor:
                    raise ValueError("unpaired starts")
                anchor = stats["panel"]
                assert (
                    stats["n"] == n
                    and stats["seed"] == seed
                    and sum(0 < h <= 25 for h in stats["hits"]) == stats["wins"]
                )
    print("Completed", time.time(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v12/grid9/locked_v1"))
    run(p.parse_args())
