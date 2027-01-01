"""Reduce the public four-domain registry to simulator reset data and
paired images. Keep the evaluation boundary of fiber.data.Archive. This
module does not load or run any model. No actual commands are exported.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from fiber import data

from .omni_v12_cache import file_digest, save_json

OUT = Path("results/multimodal/omni_v12/foundation")
REG = Path("benchmarks/multimodal/goals/reach_starts.json")
SPLIT = Path("models/multimodal/fiber_v10_clear_excluded_s0.train_split.json")
ROOT = Path("scratch/v12_registry")
TASKS = ["pusht", "reacher", "tworoom", "cube"]
FIELDS = {
    "pusht": ["state"],
    "reacher": ["qpos", "qvel"],
    "tworoom": ["proprio"],
    "cube": ["qpos", "qvel", "privileged_block_0_pos", "privileged_block_0_quat"],
}


def pack(task):
    rows = json.loads(REG.read_text())[task]
    excluded = set(json.loads(SPLIT.read_text())[task]["train_episodes"])
    x = {
        "source": file_digest(Path(__file__)),
        "archive": file_digest(Path(data.__file__)),
        "registry": file_digest(REG),
        "split": file_digest(SPLIT),
        "task": task,
        "parts": {},
    }
    seen = set()
    with data.Archive(task, root="/root/jepa-lab/data") as db:
        for group in ["joint", "confirm"]:
            part = rows[group]
            r = np.asarray(part["row"])
            ep = db.episodes
            assert len(r) == 256 and len(set(ep.ep[r])) == 256
            assert ep.ep[r].tolist() == part["episode"] and ep.st[r].tolist() == part["start"]
            assert np.array_equal(ep.ep[r], ep.ep[r + 25]) and seen.isdisjoint(part["episode"])
            seen.update(part["episode"])
            px = [db.frames(rr) for rr in [r, r + 25]]
            for k, y in zip(["initial", "goal"], px):
                assert hashlib.sha256(y.tobytes()).hexdigest() == part[k]
            both = np.r_[r, r + 25]
            assert len(set(both)) == len(both)
            order = both.argsort()
            records = {k: db._f[k][both[order]][np.argsort(order)] for k in FIELDS[task]}
            f = ROOT / f"{task}_{group}.npz"
            if not f.exists():
                temp = f.with_suffix(".pre.npz")
                np.savez_compressed(
                    temp,
                    row=r,
                    episode=ep.ep[r],
                    start=ep.st[r],
                    rgb=np.concatenate(px),
                    axes=db.act.shape[-1],
                    **records,
                )
                temp.replace(f)
            with np.load(f) as z:
                assert np.array_equal(z["row"], r) and np.array_equal(z["rgb"], np.concatenate(px))
                for k, y in records.items():
                    assert np.array_equal(z[k], y)
            overlap = sorted(excluded.intersection(part["episode"]))
            x["parts"][group] = dict(
                sha=file_digest(f), bytes=f.stat().st_size, registry=part, overlap_with_v10=overlap
            )
            print(task, group, len(overlap), f.stat().st_size, flush=True)
    dst = OUT / f"{task}.json"
    if dst.exists():
        assert json.loads(dst.read_text()) == x
    else:
        save_json(dst, x)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True, parents=True)
    for task in TASKS:
        pack(task)
