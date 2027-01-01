"""PushT entry point fixing the order of actor reset and RNG assignment.
The original no-trial manifests are kept. Pass seed as Python int per Gymnasium requirements.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import omni_v12_pfi_compound as base
from .omni_v12_cache import file_digest
from .omni_v12_cycle import read

original = base.make


def make(task, arm, fit):
    actor, weights = original(task, arm, fit)
    # The original planner creates a new generator inside reset(goal).
    # Stage the requested seed until that generator exists.
    stage = torch.Generator()
    actor.rng = stage
    reset = actor.reset

    def reseed(goal):
        current = actor.rng.initial_seed()
        reset(goal)
        actor.rng.manual_seed(current)

    actor.reset = reseed
    return actor, dict(**weights, repair=file_digest(Path(__file__)))


def frozen(fn, r):
    def extract(*args):
        x, g, v = fn(*args)
        assert "seed" not in x
        x["seed"] = [int(r["reset"])]
        return x, g, v

    return extract


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=base.ARMS["pusht"], required=True)
    p.add_argument("--fit", choices=base.SEEDS, type=int, required=True)
    a = p.parse_args()
    assert read(base.FOLDER / "pusht/plan.json") == base.manifest("pusht")
    out = base.FOLDER.parent / "compound_deterministic"
    with (
        patch.object(base, "frozen", frozen),
        patch.object(base, "make", make),
        patch.object(base, "FOLDER", out),
    ):
        assert read(out.parent / "compound/pusht/plan.json") == base.manifest("pusht")
        base.run("pusht", a.arm, a.fit)
