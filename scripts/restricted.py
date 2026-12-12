"""Episode-restricted replication for CLEAR, Short Hops and DynaGoal.

This module changes the training list before sampling, normalization or fitting
basis responses. It leaves the archived original models and public tasks alone.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch

from fiber.data import DEFAULT_PREFIX, FILE_NAMES, SEEDS, Episodes
from fiber.evaluate import save_result, sha

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models" / "restricted"
CLEAR = ROOT / "research/CLEAR-LeWM/manifests/v0.9"
DYNA = ROOT / "research/Fast-JEPA/dynagoal/cases"


@contextlib.contextmanager
def workspace():
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "models").mkdir(exist_ok=True)
    link = BASE / "data"
    if not link.exists():
        try:
            link.symlink_to(ROOT / "data", target_is_directory=True)
        except FileExistsError:
            pass
    assert link.resolve() == ROOT / "data"
    with contextlib.chdir(BASE):
        yield


def archive(task):
    with h5py.File(ROOT / "data" / FILE_NAMES[task], "r") as f:
        return np.array(f["ep_len"], dtype=int)


def reserve(e):
    task = e.task
    frozen = {}
    for path in sorted((CLEAR / task).glob("*.json")):
        p = json.loads(path.read_text())
        assert len(p["pairs"]) == 100
        subset = []
        for pair in p["pairs"]:
            i = pair["episode_id"]
            assert e.offsets[i] + pair["start_step"] == pair["start_row"]
            assert e.offsets[i] + pair["goal_step"] == pair["goal_row"]
            subset.append(i)
        frozen["clear_" + path.stem] = subset
    assert len(frozen) == 6
    for path in sorted(DYNA.glob("*_" + task + "*.json")):
        p = json.loads(path.read_text())
        v = [int(r["episode"]) for r in p["cases"]]
        assert len(v) == 100 and min(v) >= 0 and max(v) < len(e.lengths)
        frozen["dyna_" + path.stem] = v
    assert len(frozen) == 11
    if task == "pusht":
        for d in [50, 75]:
            frozen[f"shorthops{d}"] = e.ep[e.public(n=200, seed=42, d=d)].tolist()
    if task == "tworoom":
        frozen["long100"] = e.ep[e.public(n=50, seed=42, d=100)].tolist()
    return frozen


def name(e):
    return f"{e.task}_{e.prefix}"


def selected(e):
    panels = reserve(e)
    ids = np.unique(np.concatenate(list(panels.values()))).astype(int)
    tr = np.setdiff1d(e.train, ids)
    val = np.setdiff1d(e.val, ids)
    assert not np.intersect1d(np.r_[tr, val], ids).size
    # Preserve the order of the original split wherever possible.
    train = e.train[np.isin(e.train, tr)]
    valid = e.val[np.isin(e.val, val)]
    return dict(
        task=e.task,
        prefix=int(e.prefix),
        initial_train=len(e.train),
        training=train.tolist(),
        validation=valid.tolist(),
        removed=int(len(e.train) - len(tr)),
        excluded_ids=ids.tolist(),
        panels=panels,
        training_sha=hashlib.sha256(np.array(train, dtype="<i8").tobytes()).hexdigest(),
        original_overlap={k: int(np.isin(v, e.train).sum()) for k, v in panels.items()},
    )


def setup():
    BASE.mkdir(exist_ok=True, parents=True)
    for task, limit in DEFAULT_PREFIX.items():
        n = archive(task)
        for bound in sorted(set([limit] + ([int(n.sum())] if task == "pusht" else []))):
            e = Episodes(n, bound, task)
            spec = selected(e)
            print(
                task,
                bound,
                "old",
                spec["initial_train"],
                "new",
                len(spec["training"]),
                "val",
                len(spec["validation"]),
                "excluded",
                len(spec["excluded_ids"]),
                "overlaps",
                list(spec["original_overlap"].values()),
                flush=True,
            )
            path = BASE / (name(e) + ".json")
            if path.exists():
                assert json.loads(path.read_text()) == spec
            else:
                save_result(path, spec)


@contextlib.contextmanager
def isolate():
    original = Episodes.__post_init__

    def guarded(e):
        original(e)
        src = BASE / (name(e) + ".json")
        match = json.loads(src.read_text())
        assert match == selected(e)
        e.train = np.array(match["training"], dtype=int)
        e.val = np.array(match["validation"], dtype=int)
        e.train_mask[:] = False
        e.train_mask[e.train] = True
        e.ban[match["excluded_ids"]] = True
        assert not e.train_mask[e.ban].any() and not e.ban[e.val].any()
        print("restricted", name(e), len(e.train), len(e.val), sha(src), flush=True)

    with patch.object(Episodes, "__post_init__", guarded):
        yield


def train(which, seed):
    torch.set_num_threads(2)
    print("training", which, seed, flush=True)
    suffix = f"_{seed}.pt"
    save = Path("models") / (
        {"tworoom": "room", "cube": "neural_cube", "reacher": "reach"}.get(which, which) + suffix
    )
    if which == "priors":
        from fiber import border_search, occlusion

        occlusion.fit()
        border_search.fit()
        return
    if save.exists() and save.with_suffix(".sha").exists():
        assert save.with_suffix(".sha").read_text() == sha(save)
        print("previous fit verified", save, flush=True)
        return
    torch.set_float32_matmul_precision("highest")
    if which == "cube":
        from scripts.train_neural import train

        train(task=which, seed=seed, save=save)
    elif which == "tworoom":
        from fiber.room import train

        train(seed=seed, out=save)
    elif which == "reacher":
        from fiber.reach import train

        train(seed=seed, device="cuda", save=save)
    elif which == "path":
        from fiber.pathflow import train

        train(seed=seed, steps=28000, full=True, save=save)
    elif which == "push":
        from fiber.push import train

        torch.set_float32_matmul_precision("high")
        train(seed=seed, device="cuda", hidden=192, steps=12000, bs=1024, save=save)
    elif which == "contact":
        from scripts.train_contact import train

        train(seed=seed, save=save)
    else:
        raise ValueError(which)
    d = torch.load(save, weights_only=True, map_location="cpu")
    assert d["seed"] == seed
    if "step" in d and "steps" in d:
        assert d["step"] == d["steps"] - 1
    save.with_suffix(".sha").write_text(sha(save))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--setup", action="store_true")
    p.add_argument(
        "--fit",
        nargs="+",
        choices=["tworoom", "reacher", "cube", "push", "path", "contact", "priors"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    o = p.parse_args()
    if o.setup:
        setup()
    if o.fit:
        with workspace(), isolate():
            for seed in o.seeds:
                for model in o.fit:
                    if model == "priors" and seed != o.seeds[0]:
                        continue
                    train(model, seed)
