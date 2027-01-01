"""Fresh compound shift for two manipulation tasks.

Freeze the goal derangement, actions, simulator and independent search seeds.
The monitor is downstream of the actor and has no path back into the policy.
Every arm has the same budget and 25-primitive action interval.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

from . import omni_v12_pfi_carry as carry
from . import omni_v12_pfi_compound as base
from . import omni_v12_pfi_independent as independent
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_pfi_split import BASE, FILES, OUT, SEEDS, derange, register, times

ARMS = {"cube": ["carry", "repaint"]}
FOLDER = OUT.parent / "compound_new"


def manifest(task):
    assert task == "cube"
    data, _ = register(task)
    index = read(OUT.parent / task / "index.json")
    allowed = index["splits"]["reserve"]
    if task == "pusht":
        allowed = allowed[4020:]
    assert not set(allowed) & set(data["train"])
    old = read(base.FOLDER / task / "plan.json")
    rem = sorted(set(allowed) - set(data["excluded"]) - {r["episode"] for r in old["rows"]})
    h, budget, _ = times(task, "cross")
    rng = np.random.default_rng(2184123)
    with h5py.File(BASE / (FILES[task] + ".h5")) as f:
        k = "episode_idx" if "episode_idx" in f else "ep_idx"
        episodes = np.asarray(f[k]).reshape(-1)
        start = np.asarray(f["step_idx"]).reshape(-1)
        labels, lengths = np.unique(episodes, return_counts=True)
        assert np.array_equal(labels, np.arange(len(labels)))
        assert np.all(start[np.where(start == 0)[0]] == 0) and len(np.where(start == 0)[0]) == len(labels)
    rem = [r for r in rem if lengths[r] > h]
    ids = rng.choice(rem, size=100, replace=False)
    starts = rng.integers(0, lengths[ids] - h)
    rows = []
    for block in range(2):
        seq = 76809 + block
        perm = derange(seq)
        for i in range(50):
            a = block * 50 + i
            b = block * 50 + int(perm[i])
            rows.append(
                dict(
                    episode=int(ids[a]),
                    target=int(ids[b]),
                    t=int(starts[a]),
                    u=int(starts[b]),
                    reset=262171 + a,
                    noise=seq,
                    col=i,
                    search=171800 + a,
                )
            )
    spec = dict(
        task=task,
        source=file_digest(Path(__file__)),
        inputs=file_digest(OUT / task / "panels.json"),
        rows=rows,
        arms=ARMS[task],
        seeds=list(SEEDS),
        h=h,
        commit=25,
        prefix=10,
        budget=budget + 10,
        primary="Cube. Paired influence of synthetic failed grasps. Same controls, architecture, labels, training starts, updates and random action prefix, on 100 new reserve episodes.",
    )
    dest = FOLDER / task
    dest.mkdir(exist_ok=True, parents=True)
    f = dest / "plan.json"
    if f.exists():
        assert read(f) == spec
    else:
        save_json(f, spec)
    return spec


def make(task, arm, fit):
    if arm == "carry":
        return carry.select(task, arm, fit)
    assert arm == "repaint"
    folder = OUT / task / f"independent_{fit}"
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
    p.add_argument("--arm", choices=["carry", "repaint", "lock"], required=True)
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
