"""Reproduce the Planning from Imitation draws. Block complete episodes,
including those used as cross goals, before any training or calibration.
"""

import subprocess
from pathlib import Path

import h5py  # noqa: F401
import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read

REV = "3d3dfd66f7a8b64b63adc51fe698d1d4b39a4b6a"
UP = Path("scratch/v12_pfi")
BASE = Path("/root/jepa-lab/data")
OUT = ROOT / "pfi"
FILES = {
    "pusht": "pusht_expert_train",
    "cube": "ogbench/cube_single_expert",
    "reacher": "dmc/reacher_random",
    "tworoom": "tworoom",
}
SEEDS = (3072, 3073, 3074)


def draw(ep, step, h, seed):
    ids, inv = np.unique(ep, return_inverse=True)
    last = np.full(len(ids), -1, dtype=np.int64)
    inv = inv.reshape(-1)
    np.maximum.at(last, inv, step)
    valid = np.flatnonzero(step <= last[inv] - h)
    rows = np.sort(valid[np.random.default_rng(seed).choice(len(valid) - 1, 50, replace=False)])
    assert (ep[rows + h] == ep[rows]).all() and (step[rows + h] == step[rows] + h).all()
    return rows


def derange(seed):
    p = np.random.default_rng(seed + 777).permutation(50)
    perm = np.empty_like(p)
    perm[p] = np.roll(p, 1)
    assert np.all(perm != np.arange(50))
    return perm


def times(task, setting):
    h = 50 if task == "pusht" else 25
    if setting == "far":
        h = 75 if task == "pusht" else 50
    extra = {"p3": 3, "p10": 10}.get(setting, 0)
    return h, (4 if setting == "cross" else 2) * h + extra, extra


def split(task):
    assert subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip() == REV
    subprocess.run(["git", "-C", str(UP), "diff", "--quiet", "HEAD", "--", "."], check=True)
    index = ROOT / task / "index.json"
    train = read(index)["splits"]["train"]
    path = BASE / (FILES[task] + ".h5")
    with h5py.File(path, "r") as d:
        k = "episode_idx" if "episode_idx" in d else "ep_idx"
        ep = d[k][:].astype(np.int64).reshape(-1)
        step = d["step_idx"][:].astype(np.int64).reshape(-1)
        assert len(ep) == len(step) and np.array_equal(np.unique(ep), np.arange(len(np.unique(ep))))
        assert np.array_equal(np.flatnonzero(step == 0), np.r_[0, 1 + np.flatnonzero(ep[:-1] != ep[1:])])
    panels = {}
    held = set()
    for kind in ["off", "far"]:
        h = times(task, kind)[0]
        for seed in range(1, 11):
            rows = draw(ep, step, h, seed)
            held.update(ep[rows].tolist())
            panels[f"{h}_{seed}"] = dict(
                rows=rows.tolist(),
                episodes=ep[rows].tolist(),
                starts=step[rows].tolist(),
                permutation=derange(seed).tolist(),
            )
    allowed = [i for i, x in enumerate(train) if x not in held]
    used = [train[i] for i in allowed]
    assert len(used) > 500 and set(used).isdisjoint(held)
    return dict(
        task=task,
        revision=REV,
        eval=file_digest(UP / "pfi/evaluate.py"),
        config=file_digest(UP / f"pfi/configs/eval/{task}.yaml"),
        code=file_digest(Path(__file__)),
        base=file_digest(index),
        panels=panels,
        train=used,
        excluded=sorted(held),
        seeds=list(SEEDS),
        removed=len(train) - len(used),
    ), np.array(allowed)


def register(task):
    f = OUT / task / "panels.json"
    f.parent.mkdir(exist_ok=True, parents=True)
    plan, ids = split(task)
    if f.exists():
        assert read(f) == plan
    else:
        save_json(f, plan)
    print(task, len(ids), len(plan["excluded"]), plan["removed"], flush=True)
    return plan, ids


if __name__ == "__main__":
    for task in FILES:
        register(task)
