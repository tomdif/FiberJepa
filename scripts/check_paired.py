"""Verify model and action hashes, pairing, and uncertainty for the eight-cube control study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(method, seed, split, source_root=Path(".")):
    source = Path(f"results/paired/{split}/{method}_{seed}.json")
    d = json.loads(source.read_text())
    p = d["policy"]
    assert (d["method"], d["seed"], d["split"], d["budget"]) == (method, seed, split, 1500)
    assert d["evaluator"] == sha(source_root / "scripts/compare_cubes.py")
    assert len(d["sources"]) == 10 and all(
        sha(source_root / f"fiber/multi/{k}.py") == v for k, v in d["sources"].items()
    )
    assert p["comparison"] == method and p["count"] == 8 and p["seed"] == seed
    assert p["arm"] and p["goal_xyz"] and p["strategy"] == "evidence"
    assert p["vision_sha"] == sha(f"models/dense_{seed}.pt")
    file = {"affine": "palm_affine.npz", "state": f"state_grip_{seed}.pt"}.get(
        method, f"grip_{seed}.pt"
    )
    assert p["dynamics_sha"] == sha("models/" + file)
    base, offset, k = {"dev": (170000000, 80, 5), "check": (870000000, 0, 50)}[split]
    assert d["episodes"] == k and d["offset"] == offset
    assert len(d["outcomes"]) == 5 * k
    rows = []
    for i, r in enumerate(d["outcomes"]):
        t, j = divmod(i, k)
        reset = base + (t + 1) * 100000 + j + offset
        assert (r["task_id"], r["index"], r["seed"]) == (t + 1, j + offset, reset)
        assert len(r["initial"]) == len(r["goal"]) == 64
        n = r["steps"]
        assert 0 < n <= 1500 and (r["success"] or n == 1500)
        assert r["first_hit"] == (n if r["success"] else 0)
        a = np.array(r["actions"], np.float32)
        assert a.shape == (n, 5) and np.isfinite(a).all() and np.abs(a).max() <= 1.0
        assert hashlib.sha256(a.tobytes()).hexdigest() == r["actions_sha"]
        assert len(r["call_ns"][1]) == r["scans"] and sum(map(len, r["call_ns"])) == n
        rows.append(
            (reset, r["initial"], r["goal"], n, r["success"], r["scans"], r["grasp_misses"])
        )
    return rows, sha(source)


def check(split="check", methods=("fiber", "affine", "linear", "state"), source_root=Path(".")):
    seeds = [0, 42, 3072] if split == "check" else [0]
    common = None
    record = {}
    values = {}
    for method in methods:
        run = [read(method, s, split, source_root) for s in seeds]
        groups = [rows for rows, _ in run]
        for rows in groups:
            coupled = [q[:3] for q in rows]
            if common is None:
                common = coupled
            assert coupled == common
        x = np.array([[q[3:] for q in rows] for rows in groups], float)
        n, ok, scans, miss = x.transpose(2, 0, 1)
        values[method] = dict(steps=n, success=ok, early=ok * (n <= 1000), scans=scans, misses=miss)
        record[method] = dict(
            per_seed=ok.sum(1).astype(int).tolist(),
            solved=int(ok.sum()),
            cost=float(n.mean()),
            cost_per_seed=n.mean(1).tolist(),
            cost_per_task=n.reshape(len(seeds), 5, -1).mean((0, 2)).tolist(),
            solves_within_1000=int((ok * (n <= 1000)).sum()),
            trials=int(n.size),
            mean_scans=float(scans.mean()),
            misses=int(miss.sum()),
            miss_cost=float(miss.mean()),
            receipts=[digest for _, digest in run],
        )
    n = len(common) // 5
    rng = np.random.default_rng(8744391)
    ix = rng.integers(n, size=(10000, 5, n))

    def summarize(values):
        d = values.mean(0).reshape(5, n)
        stats = d[np.arange(5)[None, :, None], ix].mean((1, 2))
        return dict(
            difference=float(d.mean()),
            ci95=np.quantile(stats, [0.025, 0.975]).tolist(),
            favor=int((values > 0).sum()),
            tie=int((values == 0).sum()),
            oppose=int((values < 0).sum()),
        )

    base = methods[0]
    delta = {}
    for method in methods[1:]:
        alt = values[method]
        diff = {
            k: summarize((alt[k] - v) * (-1 if k in ("success", "early") else 1))
            for k, v in values[base].items()
        }
        diff["action_savings_pct"] = 100.0 * diff["steps"]["difference"] / alt["steps"].mean()
        delta[method] = diff
    return dict(
        panel=split,
        primary=base,
        seeds=seeds,
        n_starts=len(common),
        models=record,
        vs=delta,
        design="Matched initial states and target coordinates across all methods and trained seeds. Resample starts within tasks. Positive differences favor primary.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["check", "dev"], default="check")
    p.add_argument("--methods", nargs="+", default=["fiber", "affine", "linear", "state"])
    p.add_argument(
        "--source-root",
        type=Path,
        default=Path("."),
        help="Original evaluator checkout for the source hash checks (research-snapshot-v1 for the released runs)",
    )
    p.add_argument("--out")
    o = p.parse_args()
    d = check(o.split, o.methods, o.source_root)
    if o.out:
        Path(o.out).write_text(json.dumps(d, allow_nan=False, indent=2) + "\n")
    for method, row in d["models"].items():
        print(method, row["solved"], round(row["cost"], 2), row["misses"])
        if method in d["vs"]:
            v = d["vs"][method]["steps"]
            print("actions saved", round(v["difference"], 2), np.round(v["ci95"], 2))
