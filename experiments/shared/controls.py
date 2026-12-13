"""Fixed alternatives to the deployed policy. All rules are shared across tasks.

No control updates deployment code. In particular the clipping control changes
only the operation that enforces a common action sum on candidate paths.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from types import FunctionType

import torch

from fiber.shared import direct, planner, tracker
from fiber.shared.interface import sha256
from fiber.shared.passage import Passage
from fiber.shared.policy import PARAMETERS, PRIMARY, controller

from .transcript import FITS, check

WEIGHTS = Path("models/shared")
GLOBAL = ("no_global_code", "no_codes")
LOCAL = ("no_local_code", "no_codes")
SETTINGS = {
    "shared": PRIMARY,
    "smooth": replace(PRIMARY, via=0, approach=0, bends=64),
    "clip": PRIMARY,
    "no_motion": replace(PRIMARY, effect=0.0),
    "no_late": replace(PRIMARY, feedback=0.0, persistence=0.0, stalled=False),
    "no_local_code": PRIMARY,
    "no_global_code": PRIMARY,
    "no_codes": PRIMARY,
}
INTERNAL = (*SETTINGS, "paths", "simple")
ALL = (*INTERNAL, "e5")


def bounded(trial, total):
    """Keep only the common actuator bound. No adjustment to match a sum."""
    return trial.clamp(-1, 1)


def substitution(method, fn):
    """Bind a private copy of the same Python method to a different projection.

    The code object, defaults and closure are identical. Each method gets a
    private globals dictionary. No module, other trial or model is patched.
    """
    check(
        method.__globals__["project"] is planner.project and "project" in method.__code__.co_names,
        "Unexpected projection binding",
    )
    return FunctionType(
        method.__code__,
        dict(method.__globals__, project=fn),
        method.__name__,
        method.__defaults__,
        method.__closure__,
    )


class Clipped(Passage):
    # Initial smooth alternatives and detours, approaches, the reused suffix
    # and all second-round proposals go through the same substitution.
    candidates = substitution(Passage.candidates, bounded)
    bank = substitution(Passage.bank, bounded)
    decide = substitution(Passage.decide, bounded)


def stem(arm, seed):
    check(seed in FITS and arm in INTERNAL, "Unknown fit")
    if arm == "paths":
        return f"shared_full_{seed}"
    if arm == "simple":
        return f"shared_plain_{seed}"
    base = "actions" if arm in GLOBAL else "full"
    local = "velocity" if arm in LOCAL else "local"
    return f"tracker_shared_{base}_{seed}_{local}"


def model_file(arm, seed, weights=WEIGHTS):
    return weights / (stem(arm, seed) + ".pt")


def make(arm, seed, device="cpu", weights=WEIGHTS):
    if arm == "e5":
        from .practice import peer

        return peer(seed, device)
    path = model_file(arm, seed, weights)
    if arm == "paths":
        return planner.make(path, device, "paths")
    if arm == "simple":
        return direct.make(path, device, "bare")
    if arm == "shared":
        return controller(path, device)
    net, info = tracker.load(path)
    cls = Clipped if arm == "clip" else Passage
    agent = cls(net, str(device), SETTINGS[arm], info)
    if arm == "clip":
        agent.meta["experiment"] = "clamp_all_candidates"
    check(
        agent.meta["forecasts"] == 225 and agent.meta["parameters"] == PARAMETERS,
        "Unmatched search",
    )
    return agent


def complete(path, variant, seed):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    check(
        ck["variant"] == variant
        and ck["seed"] == seed
        and ck["step"] + 1 == ck["steps"]
        and not ck.get("small"),
        "Fit",
    )
    check(all(torch.isfinite(t).all() for t in ck["model"].values()), "Nonfinite weights")
    return ck


def compose(seed, weights=WEIGHTS):
    """Make matched exports with only the alternative global weights swapped in."""
    torch.set_num_threads(2)
    parent = weights / f"shared_actions_{seed}.pt"
    base = complete(parent, "actions", seed)
    trained = complete(weights / f"shared_full_{seed}.pt", "full", seed)
    for k in ("sources", "parameters", "bs", "steps", "lr", "data", "config", "precision", "graph"):
        check(base[k] == trained[k], f"Training mismatch in {k}")
    check(base["steps"] == 32000 and base["bs"] == 128, "Training regime")
    for label, original in zip(GLOBAL, ("shared", "no_local_code"), strict=True):
        before = model_file(original, seed, weights)
        model = complete(before, "tracker", seed)
        files = model["source"].copy()
        prior = f"shared_full_{seed}.pt"
        check(files.pop(prior) == sha256(weights / prior), "Parent mismatch")
        check(all(sha256(weights / k) == v for k, v in files.items()), "Other sources")
        net, _ = tracker.load(before)
        net.backbone.load_state_dict(base["model"], strict=True)
        check(
            all(
                torch.equal(v, model["model"][k])
                for k, v in net.state_dict().items()
                if not k.startswith("backbone.")
            ),
            "More than the global network changed",
        )
        module = "experiments/shared/controls.py"
        out = {
            **model,
            "source": {parent.name: sha256(parent), **files},
            "files": {**model["files"], module: sha256(Path(module))},
            "model": net.state_dict(),
        }
        target = model_file(label, seed, weights)
        with target.open("xb") as f:
            torch.save(out, f)
        other, _ = tracker.load(target)
        check(all(torch.equal(v, other.state_dict()[k]) for k, v in out["model"].items()), "Export")
        print(target, sha256(target))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seed", choices=FITS, type=int)
    compose(**vars(cli.parse_args()))
