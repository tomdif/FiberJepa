"""Reconstruct first reach choices from the archived proposals, after scoring.

At command 45 the reference is a known waypoint for every joint, even
when the start and the visual target differ. Each candidate adds a seeded
perturbation, rescaled independently on each joint. Recover all possible
indices, retaining ambiguity rather than picking the nearest signature.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .forecast import coefficients, commanded
from .motion import HOME, bounds
from .records import BASE, CHUNK, PARTS, ROOT, VARIANTS, collect, require, table

MODELS = Path("models/behavior/forecast.npz")
READY = 45
TOL = 2e-7  # Commands sent as float32, within [-2.4, 2.0] radians


def signature(arm, gain):
    side = 1 if arm == "left" else -1
    ready = np.array(
        [1.025, -1.45, -0.47, -0.32, 0.31 * side, -0.26 * side, -1.48, 0.1 * side, 0.55, 0]
    )
    lo, hi = bounds(side)
    w = np.random.default_rng(4183).normal(size=(32, 4, 10)) * np.array([0.035] * 3 + [0.09] * 7)
    w[0] = 0
    w[..., :2] = 0
    t = READY / 333
    arc = np.sin(np.pi * t * np.arange(1, 5)) * (1 - t)
    delta = (arc @ w) * np.clip(np.minimum(ready - lo, hi - ready) / 0.12, 0.0, 1.0)
    # The endpoint projection also adds a term depending on later commands.
    # Bound it over every possible starting state and target. Per-joint
    # masks, the time envelope and sine bases all have magnitude <= 1.
    h = coefficients(gain, 333)
    bound = h[READY - 1] * h.sum(0) / np.square(h).sum(0)
    require((bound * np.abs(w).sum(1)).max() < 1.0e-12, "Projection matters")
    return ready, delta


def decode(action, weights):
    """Use only the archived 45th action of an uninterrupted first reach."""
    action = np.asarray(action)
    arms = [
        arm
        for arm, j in (("left", 7), ("right", 15))
        if (action[j : j + 7] != HOME[j : j + 7]).any()
    ]
    require(len(arms) == 1, "Moving arm")
    arm = arms[0]
    ready, delta = signature(arm, weights[arm + "_gain"])
    diff = commanded(action, arm) - ready
    # Joint-limit scaling can shrink each delta by a factor in [0, 1].
    ok = ((diff >= np.minimum(delta, 0) - TOL) & (diff <= np.maximum(delta, 0) + TOL)).all(1)
    choices = np.flatnonzero(ok).tolist()
    require(choices, "No candidate compatible with observation")
    return arm, choices


def identify(row, chunks, weights):
    before = row["first_reach_before"]
    pair = dict(
        policy=row["policy"],
        instance=row["instance"],
        before=before,
        arm="",
        index="",
        compatible="",
        reach_hash="",
    )
    if before < 0:
        return pair
    start = before // CHUNK
    pair["reach_hash"] = chunks[start]["frame"]
    if row["steps"] - before < READY:
        return pair
    k, l = divmod(READY - 1, CHUNK)
    require(
        all(c["phase"] == "reach" and c["attempts"] == 1 for c in chunks[start : start + k + 1]),
        "Short reach",
    )
    arm, allowed = decode(chunks[start + k]["actions"][l], weights)
    pair.update(arm=arm, compatible="|".join(map(str, allowed)))
    if row["policy"] == "direct":
        require(0 in allowed, "Reference action differs")
        pair["index"] = 0
    elif len(allowed) == 1:
        pair["index"] = allowed[0]
    return pair


def matched(rows, root, weights):
    cache = {}
    pairs = []
    for r in rows:
        group = r["group"]
        if group not in cache:
            f = root / group / "proposals.jsonl"
            cache[group] = [json.loads(line) for line in f.read_text().splitlines()]
        pos = PARTS[group.split("_")[1]].index(r["instance"] - 301)
        pairs.append(identify(r, [q[pos] for q in cache[group]], weights))
    return pairs


def summary(pairs):
    data = {(p["policy"], p["instance"]): p for p in pairs}
    grid = {(k, i) for k in VARIANTS for i in range(301, 311)}
    require(len(pairs) == len(grid) and set(data) == grid, "Incomplete pairing")
    out = {}
    for control in VARIANTS[1:]:
        both = [(data["fiber", i], data[control, i]) for i in range(301, 311)]
        known = [(a, b) for a, b in both if "" not in (a["index"], b["index"])]
        out[control] = dict(
            identified=len(known),
            same_input=sum(a["reach_hash"] == b["reach_hash"] for a, b in known),
            same_arm=sum(a["arm"] == b["arm"] for a, b in known),
            same_index=sum(a["index"] == b["index"] for a, b in known),
            same_arm_and_index=sum(
                (a["index"], a["arm"]) == (b["index"], b["arm"]) for a, b in known
            ),
        )
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--root", type=Path, help=f"Verify proposals under {ROOT} or another directory"
    )
    cli.add_argument("--weights", type=Path, default=MODELS)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    path = BASE / "reach-pairs.csv"
    if args.root is not None:
        rows = collect(args.root)
        with np.load(args.weights, allow_pickle=False) as weights:
            pairs = matched(rows, args.root, weights)
        if args.write:
            path.write_text(table(pairs))
        else:
            require(path.read_text() == table(pairs), "Different reach table")
    else:
        require(not args.write, "Specify the proposal root before writing results")
        with path.open() as f:
            pairs = list(csv.DictReader(f))
        with (BASE / "public.csv").open() as f:
            rows = list(csv.DictReader(f))
        for q in pairs:
            q["instance"] = int(q["instance"])
            q["before"] = int(q["before"])
            if q["index"] != "":
                q["index"] = int(q["index"])
    before, after = {}, {}
    for r, pair in zip(rows, pairs, strict=True):
        name = r["policy"]
        require(
            name == pair["policy"] and int(r["instance"]) == pair["instance"], "Mismatched scores"
        )
        k = int(r["first_reach_before"])
        require(k == pair["before"] and k >= 0 and int(r["attempts"]) == 1, "Expected one reach")
        options = list(map(int, pair["compatible"].split("|")))
        require(
            0 <= min(options) <= max(options) < 32 and len(options) == len(set(options)),
            "Candidate range",
        )
        require(
            pair["arm"] in ("left", "right") and len(pair["reach_hash"]) == 64, "Reach metadata"
        )
        if name == "direct":
            require(0 in options and pair["index"] == 0, "Reference path")
        else:
            require(
                pair["index"] == (options[0] if len(options) == 1 else ""), "Selection ambiguity"
            )
        before.setdefault(name, []).append(k)
        after.setdefault(name, []).append(int(r["steps"]) - k)

    def describe(v):
        return dict(mean=math.fsum(v) / len(v), min=min(v), max=max(v))

    report = dict(
        paired=summary(pairs),
        before={k: describe(before[k]) for k in VARIANTS},
        after={k: describe(after[k]) for k in VARIANTS},
    )
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    dest = BASE / "reach-pairs.json"
    if args.write:
        dest.write_text(text)
    else:
        require(dest.read_text() == text, "Different reach summary")
    print(report["paired"])


if __name__ == "__main__":
    main()
