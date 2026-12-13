"""Export and verify a single checkpoint containing the frozen visual modules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fiber.shared.tracker import Tracker, load

from .data import check, digest
from .palette import PATH
from .plain import DEFAULT


def checked(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    check(ck["step"] + 1 == ck["steps"] and not ck.get("small"), "Incomplete model")
    check(all(torch.isfinite(t).all() for t in ck["model"].values()), "Invalid weights")
    return ck


def combine(backbone, submodel, dest):
    torch.set_num_threads(2)
    base = checked(backbone)
    seed = base["seed"]
    check(base["config"]["architecture"] in ("FiberOne", "SharedFiber"), "Base architecture")
    flow = base["config"]["architecture"] == "FiberOne"
    check(flow or base["variant"] == "full", "Base")
    attention = DEFAULT / f"roles_{seed}.pt"
    local = DEFAULT / f"{submodel}_{seed}.pt"
    gaze = checked(attention)
    motion = checked(local)
    check(motion["attention"] == digest(attention), "Different role network")
    check(motion["seed"] == gaze["seed"] == seed and motion["variant"] == submodel, "Fit mismatch")
    check(
        {t: base["data"][t]["frames"] for t in base["data"]}
        == dict(tworoom=699785, reacher=51054, cube=223914, pusht=362873),
        "Pool",
    )
    model = Tracker(json.loads(PATH.read_bytes())["centers"], flow=flow)
    modules = (model.backbone, model.lens.roles, model.lens.local)
    for module, packet in zip(modules, (base, gaze, motion), strict=True):
        module.load_state_dict(packet["model"], strict=True)
    ckpt = dest / f"tracker_{backbone.stem}_{submodel}.pt"
    check(not ckpt.exists(), "Existing tracker")
    dest.mkdir(parents=True, exist_ok=True)
    params = sum(p.numel() for p in model.parameters())
    check(
        params == sum(sum(p.numel() for p in pset.parameters()) for pset in modules),
        "Incomplete export",
    )
    stages = dict(primary=base["steps"], attention=gaze["steps"], motion=motion["steps"])
    if flow:
        stages["initial"] = 32000
    steps = sum(stages.values())
    paths = (backbone, attention, local)
    files = [
        "fiber/shared/" + s + ".py"
        for s in ("lens", "parts", "roles", "interaction", "local", "tracker")
    ]
    files += ["experiments/shared/combine.py", str(PATH)]
    meta = dict(
        variant="tracker",
        seed=seed,
        stages=stages,
        step=steps - 1,
        steps=steps,
        small=False,
        config=dict(flow=flow),
        source={p.name: digest(p) for p in paths},
        files={f: digest(f) for f in files},
        parameters=params,
        model=model.state_dict(),
    )
    torch.save(meta, ckpt)
    other, _ = load(ckpt)
    check(
        all(torch.equal(v, other.state_dict()[k]) for k, v in meta["model"].items()),
        "Export mismatch",
    )
    print(ckpt, steps, params, digest(ckpt), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("backbone", type=Path)
    cli.add_argument("--submodel", choices=("local", "velocity"), default="local")
    cli.add_argument("--dest", type=Path, default=DEFAULT)
    combine(**vars(cli.parse_args()))
