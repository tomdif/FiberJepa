"""Check the effect of the predictive loss using the same frozen disturbances."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import omni_v12_pfi_carry as carry
from . import omni_v12_pfi_compound as base
from . import omni_v12_pfi_disjoint as independent
from . import omni_v12_pfi_new_panel as original
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import OUT, SEEDS

FOLDER = OUT.parent / "compound_control"


def manifest(task):
    assert task == "cube"
    plan = original.manifest(task)
    plan.update(
        source=file_digest(Path(__file__)),
        reference=file_digest(original.FOLDER / task / "plan.json"),
        arms=["disjoint"],
        primary="Compare the predictive training losses at fixed training interventions. This panel has already been observed.",
    )
    p = FOLDER / task / "plan.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert read(p) == plan
    else:
        save_json(p, plan)
    return plan


def make(task, arm, fit):
    assert arm == "disjoint"
    folder = OUT / task / f"disjoint_{fit}"
    done = read(folder / "done.json")
    assert done["sha"] == file_digest(folder / "model.pt") and done["plan"] == file_digest(
        folder / "run.json"
    )
    s = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    assert s["meta"]["source"] == file_digest(Path(independent.__file__)) and s["meta"]["seed"] == fit
    model = independent.Tether(s["cfg"])
    model.load_state_dict(s["state"])
    return carry.Carry(
        model.eval().to(memory_format=torch.channels_last), s["meta"]["physics"], "carry"
    ), dict(
        **done,
        trainer=s["meta"]["source"],
        policy=file_digest(Path(carry.__file__)),
        driver=file_digest(Path(__file__)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=SEEDS, default=3072)
    p.add_argument("--arm", choices=["disjoint", "lock"], required=True)
    a = p.parse_args()
    manifest("cube")
    if a.arm != "lock":
        fixed = manifest("cube")
        with (
            patch.object(base, "make", make),
            patch.object(base, "FOLDER", FOLDER),
            patch.object(base, "manifest", lambda task: fixed),
        ):
            base.run("cube", a.arm, a.fit)
