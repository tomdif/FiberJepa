"""Pair every trained model on the same PushT rows and cluster by source episode."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/anchor")
SEEDS = [0, 42, 3072]


def data(mode, budget, split):
    groups = {}
    for seed in SEEDS:
        for ev in [0, 1, 42] if split == "official" else [42]:
            obj = json.loads((ROOT / f"{mode}_{budget}_s{seed}_{split}_e{ev}.json").read_text())
            assert obj["history"] and obj["budget"] == 50 and obj["offset"] == obj["commit"] == 25
            assert obj["policy"]["mode"] == mode and obj["policy"]["seed"] == seed
            assert obj["n"] == (100 if split == "official" else 2000)
            for row in obj["outcomes"]:
                assert row["success"] == (row["first_hit"] != 0)
                key = (ev, row["episode"], row["row"], seed)
                assert key not in groups
                groups[key] = (row["first_hit"], obj["policy"]["ckpt"])
    return groups


def cluster_difference(d, ep):
    # Repeated windows and trained model seeds remain together.
    idx, groups = np.unique(ep, return_inverse=True)
    totals = np.bincount(groups, weights=d)
    weights = np.bincount(groups)
    rng = np.random.default_rng(3402)
    draws = []
    for i in range(100):
        sample = rng.integers(0, len(idx), size=(100, len(idx)))
        draws.extend(totals[sample].sum(1) / weights[sample].sum(1))
    return dict(
        gain=float(100 * d.mean()),
        ci=(100 * np.percentile(draws, [2.5, 97.5])).tolist(),
        first_only=int((d > 0).sum()),
        other_only=int((d < 0).sum()),
    )


def report(split, budget):
    models = ["slack", "fixed", "free", "wide"]
    observations = {k: data(k, budget, split) for k in models}
    ref = observations["slack"]
    keys = sorted(ref)
    ep = np.asarray([r[1] for r in keys])
    results = dict(
        split=split,
        budget=budget,
        n=len(keys),
        episodes=len(set(ep)),
        rows=len(set(v[2] for v in keys)),
        performance={},
        differences={},
    )
    series = {}
    for k, d in observations.items():
        assert keys == sorted(d) and all(d[r][1] == ref[r][1] for r in keys)
        x = np.array([d[r][0] for r in keys])
        steps = np.where(x, x, 50)
        series[k] = dict(first=((x > 0) & (x <= 25)).astype(int), total=(x > 0).astype(int))
        results["performance"][k] = dict(
            first=int(series[k]["first"].sum()),
            total=int(series[k]["total"].sum()),
            mean_steps=float(steps.mean()),
        )
    for left, right in [("slack", "free"), ("fixed", "free"), ("fixed", "wide")]:
        results["differences"][f"{left}-{right}"] = {
            metric: cluster_difference(series[left][metric] - series[right][metric], ep)
            for metric in ["first", "total"]
        }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("reports/anchor.json"))
    args = p.parse_args()
    results = [report("official", b) for b in ["16x2", "64x4", "192x10"]] + [
        report("reserve", "16x2")
    ]
    print(json.dumps(results[-1], indent=2))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
