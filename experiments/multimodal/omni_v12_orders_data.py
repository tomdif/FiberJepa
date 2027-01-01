"""Validate the branch sets and freeze unique starting images before training.

Only the training split is made available to the optimizer. The boundaries
are determined by starting image digests in the original collection order.
Repeated target images remain part of each four-way prediction problem.
"""

from pathlib import Path

import numpy as np
import torch

from . import omni_v12_orders as s
from .omni_v12_cache import file_digest, save_json

OUT = s.OUT.parent / "orders_data"
PLAN = OUT / "plan.json"
read = s.read


def check(key, split, lo, lock):
    src = s.OUT / f"{key}_{split}_{lo:04}.json"
    part = read(src)
    assert (part["domain"], part["split"], part["lo"], part["plan"]) == (key, split, lo, lock)
    assert len(part["rows"]) == s.CHUNK
    raw = s.CACHE / (src.stem + ".npz")
    assert file_digest(raw) == part["sha"] and raw.stat().st_size == part["size"]
    with np.load(raw, allow_pickle=False) as data:
        b = {k: data[k] for k in data.files}
    j = 0
    for i, r in enumerate(part["rows"], lo):
        assert i == r["i"]
        seed, pre, u = s.tape(key, split, i, r["axes"])
        assert seed == r["seed"] and len(pre) == r["history"]
        assert r["tape"] == s.sha(np.concatenate([pre, u.reshape(-1, 4, 8)]))
        if "reject" in r:
            assert r["reject"] in ("terminated", "render")
            continue
        assert r["resets"] == 4 and r["steps"] == 4 * (16 + 4 * len(pre))
        assert r["delta"] <= 1 and r["mean"] < 0.01
        x = b["context"][j]
        g = b["goals"][j]
        assert (
            x.shape == (2, 112, 112, 3) and g.shape == (4, 4, 112, 112, 3) and x.dtype == g.dtype == np.uint8
        )
        assert i == b["index"][j] and r["axes"] == b["axes"][j]
        assert (
            s.sha(x) == r["context"]
            and s.sha(x[1]) == r["current"]
            and s.sha(g) == r["goals"]
            and [s.sha(z[-1]) for z in g] == r["endpoints"]
        )
        assert (
            np.array_equal(u[::2], u[1::2, ::-1])
            and np.array_equal(u, b["commands"][j])
            and float(len(pre) > 0) == b["visible"][j]
        )
        assert np.array_equal(pre[-1] if len(pre) else np.zeros((4, 8)), b["previous"][j])
        j += 1
    assert all(len(v) == j for v in b.values())
    return src.name, file_digest(src), part["rows"], b


def scan(split=None, device="cuda"):
    if split is not None:
        manifest = read(PLAN)
        assert manifest["code"] == file_digest(Path(__file__)) and split in s.SPLITS
    locks = [file_digest(s.OUT / f"plan_{w}.json") for w in range(s.WORKERS)]
    assert len(set(locks)) == 1
    p = read(s.OUT / "plan_0.json")
    assert p["code"] == file_digest(Path(s.__file__)) and p["sim"] == file_digest(Path(s.evaluate.__file__))
    assert (p["domains"], p["splits"], p["chunk"], p["workers"], p["seed"]) == (
        s.TASKS,
        s.SPLITS,
        s.CHUNK,
        s.WORKERS,
        s.FIRST,
    )
    seen = set()
    idx = {}
    parts = {}
    batches = []
    sizes = []
    for fold, n in s.SPLITS.items():
        if split is not None and fold != split:
            continue
        idx[fold] = {}
        for key in s.TASKS:
            ids = []
            for lo in range(0, n, s.CHUNK):
                label, h, rows, b = check(key, fold, lo, locks[0])
                parts[label] = h
                if split is None:
                    for r in rows:
                        if "reject" not in r and r["current"] not in seen:
                            ids.append(r["i"])
                            seen.add(r["current"])
                else:
                    assert manifest["parts"][label] == h and manifest["plan"] == locks[0]
                    if b:
                        keep = np.isin(b["index"], manifest["ids"][fold][key])
                        ids.extend(b["index"][keep].tolist())
                        batches.append({k: v[keep] for k, v in b.items()})
            idx[fold][key] = ids
            sizes.append(len(ids))
    if split is not None:
        assert idx[split] == manifest["ids"][split]
        return {
            k: torch.from_numpy(np.concatenate([chunk[k] for chunk in batches])).to(device)
            for k in batches[0]
        }, sizes
    d = dict(
        code=file_digest(Path(__file__)),
        plan=locks[0],
        parts=parts,
        ids=idx,
        criterion="Visit training first, development second and reserved last. Keep the first valid set for every unique current RGB image in the whole collection. Do not condition inclusion on movement or the distinctness of endpoints. Keep the reserved split closed to scoring during development.",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    if PLAN.exists():
        assert read(PLAN) == d
    else:
        save_json(PLAN, d)
    print("sealed", file_digest(PLAN), sizes, flush=True)


if __name__ == "__main__":
    scan()
