"""Regenerate the exploratory timing comparison and compare public-source reruns."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .control import RULES
from .phase import PHASES
from .sources import DOC, digest, require, write


def read(path, rows):
    with np.load(path, allow_pickle=False) as q:
        first = q["first"]
        acts = q["actions"]
        meta = json.loads(q["record"].tobytes())
    n = meta["n"]
    require(meta["rows"] == rows and n == len(rows), "Endpoint list")
    require(
        first.shape == (n,) and first.dtype.kind == "i" and ((first >= 0) & (first <= 30)).all(),
        "Hits",
    )
    require(
        acts.shape == (n, 30, 5)
        and acts.dtype == np.float32
        and np.isfinite(acts).all()
        and np.abs(acts).max() <= 1,
        "Commands",
    )
    used = np.where(first > 0, first, 30)
    require((acts[np.arange(30)[None] >= used[:, None]] == 0).all(), "Action after termination")
    return first, acts, meta


def stats(first):
    return dict(
        by={str(t): int(((first > 0) & (first <= t)).sum()) for t in (10, 15, 20, 25, 30)},
        capped=float(np.where(first, first, 30).mean()),
    )


def run(root):
    rows = json.loads((DOC / "panels.json").read_text())["dev"]
    stats_by_rule = {}
    controls = {}
    digests = {}
    for k in (*RULES, *PHASES):
        file = root / "dev" / f"{k}_0.npz"
        y, actions, m = read(file, rows)
        require(m["rule"] == k and m["seed"] == 0, "Development cell")
        digests[str(file.relative_to(root))] = digest(file)
        stats_by_rule[k] = stats(y)
        if k == "clasp5":
            controls["development"] = (y, actions, m)
    for version in ("public-source", "repeat"):
        file = root / "recheck" / (version + ".npz")
        controls[version] = read(file, rows)
        digests[str(file.relative_to(root))] = digest(file)
    compare = {}
    for key, left in combinations(controls, 2):
        first, action, meta = controls[key]
        other, act, ref = controls[left]
        require(meta["model"] == ref["model"] and meta["rule"] == ref["rule"] == "clasp5", "Model")
        err = np.abs(action.astype(float) - act)
        changed = np.where(err.any(-1))
        compare[f"{key} vs {left}"] = dict(
            first_changes=int((first != other).sum()),
            max_abs=float(err.max()),
            sum_abs=float(err.sum()),
            values=int(np.count_nonzero(err)),
            changed_commands=[[int(i), int(t) + 1] for i, t in zip(*changed, strict=True)],
        )
    small = {}
    for model in ("hjepa_l4", "lewm"):
        file = root / "dev" / f"{model}_42.json"
        digests[str(file.relative_to(root))] = digest(file)
        pack = json.loads(file.read_text())
        require(pack["split"] == "dev" and pack["n"] == 2, "Pilot only")
        small[model] = [v["first"] for v in pack["rows"]]
    return dict(methods=stats_by_rule, verification=compare, files=digests, smoke_only=small)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/stride"))
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    report = run(args.root)
    if args.out:
        write(args.out, report)
    else:
        require(report == json.loads((DOC / "development.json").read_text()), "Development records")
    print(report["verification"])
