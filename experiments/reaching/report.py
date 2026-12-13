"""Open recorded outcomes only after the public, label-free selection receipt."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.decision.analysis import selected
from experiments.decision.source import HOME, archive, dataset, digest
from experiments.tempo.statistics import intervals
from experiments.transfer.records import read, require, sha, write

from .choose import BOOT, CHOICES, DOC, DRAWS, KEYS, LOCK, PAIRS, RUN, push, verify
from .inputs import BASE, SOURCE_ID, SPLITS, load

IN = DOC / "patterns.json"
OUT = DOC / "scores.json"


def observe(root, folder):
    data = read(CHOICES)
    require(data["registration"] == sha(LOCK) and set(data["splits"]) == set(SPLITS), "Receipt")
    # Finish checking all identities and all predictions before either label file.
    sets = {}
    used = set()
    result = {}
    with dataset(root) as z:
        for k in SPLITS:
            with np.load(folder / (k + ".npz"), allow_pickle=False) as f:
                pred = dict(f)
            bank = load(z, k)
            require(
                {p: digest(arr) for p, arr in pred.items()} == data["splits"][k]["selected"],
                "Changed decision",
            )
            require(np.array_equal(bank[SOURCE_ID], pred["sources"]), "Source alignment")
            require(not used & set(pred["sources"]), "Overlap")
            used.update(pred["sources"])
            sets[k] = (bank["candidate_ids"], pred)
        for k, (ids, pred) in sets.items():
            y = archive(z, f"{BASE}/{k}/labels.npz", ["success"])["success"]
            require(y.shape == ids.shape and y.dtype == bool, "Label type")
            counts = {}
            for s in push.BASIS:
                hits = selected(ids, pred[str(s)], y)
                require(hits.shape == (len(y), len(KEYS)), "Outcome dimensions")
                patterns = Counter("".join(map(str, row)) for row in hits.astype(int))
                counts[str(s)] = dict(sorted(patterns.items()))
            result[k] = dict(
                successes=int(y.sum()),
                reachable=int(y.any(1).sum()),
                all_good=int(y.all(1).sum()),
                patterns=counts,
            )
    return dict(receipt=sha(CHOICES), order=list(KEYS), splits=result)


def analyze(group, n, seed, draws):
    rows = group["patterns"][str(seed)]
    require(
        all(
            len(k) == len(KEYS) and set(k) <= {"0", "1"} and type(x) is int and x >= 1
            for k, x in rows.items()
        ),
        "Invalid pattern",
    )
    raw = np.concatenate([np.tile([int(b) for b in k], (x, 1)) for k, x in sorted(rows.items())])
    require(
        raw.shape == (n, len(KEYS)) and raw.any(1).sum() <= group["reachable"] <= n, "Bank coverage"
    )
    require(0 <= group["all_good"] <= raw.all(1).sum(), "Trivial banks")
    data = dict(zip(KEYS, raw.T, strict=True))
    hits = {name: int(y.sum()) for name, y in data.items()}
    diffs = np.stack([data[u] - data[v] for u, v in PAIRS], 1)
    bounds = intervals(100.0 * diffs, [0.95] * len(PAIRS), draws, BOOT)
    compare = {}
    for (u, v), delta, ci in zip(PAIRS, diffs.T, bounds, strict=True):
        compare[u + "__" + v] = dict(
            wins=int((delta > 0).sum()),
            losses=int((delta < 0).sum()),
            ties=int((delta == 0).sum()),
            pp=round(100.0 * float(delta.mean()), 6),
            interval95_pp=ci,
        )
    return dict(hits=hits, paired=compare)


def report(record, draws=DRAWS):
    require(
        record["receipt"] == sha(CHOICES) and record["order"] == list(KEYS), "Different choices"
    )
    require(set(record["splits"]) == set(SPLITS), "Unexpected split")
    results = {}
    for name, n in SPLITS.items():
        group = record["splits"][name]
        require(set(group["patterns"]) == set(map(str, push.BASIS)), "Seeds")
        rows = {str(s): analyze(group, n, s, draws) for s in push.BASIS}
        for tag in KEYS[:6]:
            require(len({v["hits"][tag] for v in rows.values()}) == 1, "A frozen decision changed")
        results[name] = dict(
            n=n,
            options=n * 63,
            solved_options=group["successes"],
            reachable=group["reachable"],
            all_good=group["all_good"],
            fits=rows,
        )
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--read-labels", action="store_true")
    cli.add_argument("--publish", action="store_true")
    cli.add_argument("--root", type=Path, default=HOME)
    cli.add_argument("--folder", type=Path, default=RUN)
    a = cli.parse_args()
    verify()
    r = observe(a.root, a.folder) if a.read_labels else read(IN)
    out = report(r)
    if a.publish:
        require(a.read_labels, "Real trials required")
        write(IN, r)
        write(OUT, out)
    require(r == read(IN) and out == read(OUT), "Changed comparison")
    for name, group in out.items():
        for s, row in group["fits"].items():
            print(name, s, row["hits"])


if __name__ == "__main__":
    main()
