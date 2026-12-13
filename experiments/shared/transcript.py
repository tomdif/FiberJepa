"""Verify actions in the raw rollout records and rebuild compact evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

DOCS = Path("benchmarks/shared")
REGISTRY = Path("benchmarks/artifacts")
ROOT = Path("results/shared")
TASKS = ("tworoom", "reacher", "cube", "pusht")
FITS = (0, 42, 3072)
EVAL = (0, 1, 42)
DEADLINES = (5, 10, 15, 20, 25, 30, 40, 50)


def check(ok, error):
    if not ok:
        raise ValueError(error)


def read(p):
    return json.loads(Path(p).read_bytes())


def sha(source):
    return hashlib.sha256(source).hexdigest()


def inventory(name):
    return read(REGISTRY / (name + ".json"))["files"]


def counts(a):
    first = np.asarray(a)
    check(
        first.ndim == 1 and len(first) and np.all((first >= 0) & (first <= 50)), "Invalid outcome"
    )
    hit = first > 0
    return dict(
        cases=len(first),
        solved=int(hit.sum()),
        capped=float(np.where(hit, first, 50).mean()),
        by={str(t): int((hit & (first <= t)).sum()) for t in DEADLINES},
    )


def check_trial(item, task, bound=True):
    hit = item["first_hit"]
    check(0 <= hit <= 50 and bool(hit) == item["success"], "Rollout length")
    moves = np.asarray(item["actions"], dtype="<f4")
    width = 5 if task == "cube" else 2
    check(moves.shape == (hit or 50, width), "Width or truncation")
    check(np.isfinite(moves).all(), "Nonfinite control")
    if bound:
        check(np.abs(moves).max() <= 1.000001, "Command bound")
    full = np.zeros((50, width), dtype="<f4")
    full[: len(moves)] = moves
    check(sha(full.tobytes()) == item["actions_sha256"], "Command digest")
    return tuple(item[k] for k in ("row", "episode", "start", "first_hit"))


def packet(p, manifest, raw_root=ROOT, bound=True):
    rel = ROOT / p
    content = (raw_root / p).read_bytes()
    check(sha(content) == manifest[str(rel)]["sha256"], "Changed file " + str(rel))
    run = json.loads(content)
    meta = run["config"]
    check(meta["offset"] == 25 and meta["budget"] == 50 and not meta["smoke"], "Protocol")
    check(len(run["records"]) == meta["n"], "Missing trials")
    table = [check_trial(x, meta["task"], bound) for x in run["records"]]
    check(counts([v[-1] for v in table]) == run["summary"], "Summary")
    return meta, table


def emit(path, content, write=False):
    if not isinstance(content, str):
        content = json.dumps(content, allow_nan=False, indent=2) + "\n"
    if write:
        with path.open("x") as f:
            f.write(content)
    check(path.read_text() == content, "Changed " + str(path))


def combined(groups):
    check(set(groups) == set(TASKS), "Expected four tasks")
    return {
        **{t: counts(groups[t]) for t in TASKS},
        "all": counts(np.concatenate([groups[t] for t in TASKS])),
    }
