"""Validate paired multi-cube results locally. Aggregate by task and reset, then seed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FOLDER = Path("results/multi")
LIMITS = {"double": 500, "triple": 1000, "quadruple": 1000, "octuple": 1500}


def verify(name, tag, seed, split):
    file = FOLDER / name / f"{tag}_s{seed}_{split}.json"
    d = json.loads(file.read_text())
    assert d["task"] == name and d["split"] == split and d["seed"] == seed
    assert d["budget"] == LIMITS[name] and d["tasks"] == [1, 2, 3, 4, 5]
    assert d["fresh"] and d["episodes"] == 50 and d["n"] == 250 and d["offset"] == 0
    assert d["policy"]["seed"] == seed
    data = d["outcomes"]
    base = {"paper": 970000000, "check": 870000000}[split]
    assert len(data) == 250
    for i, r in enumerate(data):
        t, b = divmod(i, 50)
        assert (r["task_id"], r["index"], r["seed"]) == (t + 1, b, base + (t + 1) * 100000 + b)
        assert 0 < r["steps"] <= d["budget"]
        assert r["first_hit"] == (r["steps"] if r["success"] else 0)
        if not r["success"]:
            assert r["steps"] == d["budget"]
        a = np.array(r["actions"], np.float32)
        assert a.shape == (r["steps"], 5) and np.isfinite(a).all() and np.abs(a).max() <= 1
        assert hashlib.sha256(a.tobytes()).hexdigest() == r["actions_sha256"]
    assert [sum(r["success"] for r in data if r["task_id"] == t) for t in range(1, 6)] == d[
        "per_task"
    ]
    assert sum(d["per_task"]) == d["successes"]
    assert abs(d["success"] - 100 * d["successes"] / d["n"]) < 1e-7
    assert abs(d["mean_actions"] - sum(r["steps"] for r in data) / len(data)) < 1e-7
    return d


def ci(difference):
    # A single start carries all trained seeds. Resample starts in each
    # task while keeping all five tasks at fixed, equal weight.
    d = difference.mean(0).reshape(5, 50)
    rng = np.random.default_rng(38041)
    ids = rng.integers(50, size=(10000, 5, 50))
    draw = d[np.arange(5)[None, :, None], ids].mean((1, 2))
    return [float(v) for v in np.quantile(draw, [0.025, 0.975])]


def summary(name, tags, split, seeds):
    record = {
        "panel": name,
        "split": split,
        "distinct_starts": 250,
        "trained_seeds": seeds,
        "methods": {},
    }
    stats = {}
    for tag in tags:
        groups = [verify(name, tag, s, split) for s in seeds]

        def mat(k):
            return np.array([[r[k] for r in g["outcomes"]] for g in groups])

        ok = mat("success").astype(float)
        a = mat("steps")
        miss = mat("grasp_misses")
        record["methods"][tag] = dict(
            per_seed=[int(x) for x in ok.sum(1)],
            rate=100 * float(ok.mean()),
            per_task=(100 * ok.reshape(len(seeds), 5, 50).mean((0, 2))).tolist(),
            misses=int(miss.sum()),
            mean_steps=float(a.mean()),
            max_steps=int(a.max()),
            per_seed_steps=a.mean(1).tolist(),
            observations=groups[0]["observations"],
            rate_at={
                b: 100 * float((ok * (a <= b)).mean())
                for b in (100, 200, 300, 400, 500, 600, 800, 1000, 1250, 1500)
                if b <= LIMITS[name]
            },
        )
        stats[tag] = ok, a, groups
    if len(tags) > 1:
        first = tags[0]
        ok, a, gg = stats[first]
        record["vs"] = {}
        for tag in tags[1:]:
            alt, b, hg = stats[tag]
            same = all(
                g["policy"]["vision_sha"] == h["policy"]["vision_sha"]
                and g["policy"]["dynamics_sha"] == h["policy"]["dynamics_sha"]
                and g["observations"] == h["observations"]
                for g, h in zip(gg, hg)
            )
            gain = (ok - alt) * 100
            record["vs"][tag] = dict(
                same_weights_and_inputs=same,
                points=float(gain.mean()),
                ci_points=ci(gain),
                steps_saved=float((b - a).mean()),
                ci_steps_saved=ci(b - a),
                percent_steps_saved=100 * (1 - float(a.mean()) / float(b.mean())),
                faster=int((a < b).sum()),
                equal=int((a == b).sum()),
                slower=int((a > b).sum()),
            )
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+", choices=LIMITS)
    p.add_argument("--tags", nargs="+", default=["fiber", "linear"])
    p.add_argument("--split", choices=["paper", "check"], default="paper")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 3072])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = [summary(n, a.tags, a.split, a.seeds) for n in a.names]
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, indent=2) + "\n")
    for r in result:
        print(r["panel"], r["split"])
        for k, v in r["methods"].items():
            print(k, v["per_seed"], v["misses"], round(v["mean_steps"], 2), v["per_task"])
        print(r.get("vs", {}))
