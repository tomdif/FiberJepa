"""Validate every action and paired start in the separate acceptance test."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/fixture")
CONDITIONS = ["clean", "drift", "light", "lag", "combined"]
SPECS = [
    ("dev", 4, "v1"),
    ("dev", 4, "v2"),
    ("dev", 8, "v1"),
    ("dev", 8, "v2"),
    ("dev", 8, "v3"),
    ("check", 4, "v2"),
    ("check", 8, "v3"),
]


def verify(split, count, version, mode, condition):
    seed, per_task, base = (0, 5, 370000000) if split == "dev" else (42, 20, 470000000)
    file = ROOT / split / f"{version}_{count}_{mode}_{seed}_{condition}.json"
    d = json.loads(file.read_text())
    assert (d["split"], d["count"], d["seed"], d["condition"], d["mode"]) == (
        split,
        count,
        seed,
        condition,
        mode,
    )
    if "adapt" not in d:
        # The old writer hashed __file__ at save time. The v2 file landed
        # during the last v1 trials, while the process kept its imported v1 code.
        assert d["source"] in {
            "dc224995a838d0946871d0291744c324c0cac03ae5a035b186c6dae02ae00009",
            "5f341a20c3df508142bd55523fb30a2d0f74e889822eb448682eee378ece2b9a",
        }
        # 0199a93 predates the configurable threshold and registration.
        assert version == "v1" and count == 4 and split == "dev" and "adapt" not in d
        d.update(threshold=0.021, adapt=False)
    assert d["adapt"] == (version != "v1") and d["threshold"] == (
        0.021 if version == "v1" else 0.008
    )
    assert d["n"] == len(d["outcomes"]) == 5 * per_task
    assert (
        d["policy"]["mode"] == mode
        and d["policy"]["seed"] == seed
        and d["policy"]["count"] == count
    )
    rows = d["outcomes"]
    for i, r in enumerate(rows):
        t, j = divmod(i, per_task)
        idx = base + (t + 1) * 100000 + j
        direction = int(np.random.default_rng([118, idx]).choice([-1, 1]))
        assert (r["task"], r["seed"], r["condition"], r["direction"]) == (
            t + 1,
            idx,
            condition,
            direction,
        )
        assert all(len(r[k]) == 64 for k in ("initial", "goal", "actions_sha"))
        a = np.array(r["actions"], np.float32)
        assert a.shape == (r["steps"], 5) and np.all(np.isfinite(a)) and np.abs(a).max() <= 1
        assert hashlib.sha256(a.tobytes()).hexdigest() == r["actions_sha"]
        assert 0 <= r["first_hit"] <= r["steps"] <= ({4: 1000, 8: 1500}[count])
        assert r["hit"] == bool(r["first_hit"])
        assert r["images"] == len(r["scans"]) == len(r["error_mm"])
        if r["requested"]:
            assert r["requested"] + 19 == r["steps"]
            assert r["scans"][-1]["max_gap_mm"] < 1000 * d["threshold"]
            assert np.count_nonzero(a[-19:]) == 0
        else:
            assert len(a) == {4: 1000, 8: 1500}[count]
        for mm in (10, 20, 40):
            assert r[f"pass{mm}"] == bool(
                r["requested"] and r["withdrawn"] and r["gap_max_mm"] <= mm
            )
        assert r["false10"] == bool(r["requested"] and not r["pass10"])
    for k in ("hit", "requested", "withdrawn", "pass10", "pass20", "pass40", "false10"):
        assert sum(bool(r[k]) for r in rows) == d["summary"][k]
    assert round(sum(r["steps"] for r in rows) / len(rows), 2) == d["summary"]["steps"]
    assert sum(r["grasp_misses"] for r in rows) == d["summary"]["missed_grasps"]
    return d


def metrics(rows):
    def col(key):
        return np.array([r[key] for r in rows])

    answer = {
        k: int(np.count_nonzero(col(k)))
        for k in ["hit", "requested", "withdrawn", "pass10", "pass20", "pass40", "false10"]
    }
    # A simultaneous first hit is distinct from a settled placement. Evaluate
    # the scores independently. The final ten gaps are aggregated in the trial.
    answer.update(
        n=len(rows),
        mean_steps=float(col("steps").mean()),
        missed_grasps=int(col("grasp_misses").sum()),
        first_hits_withdrawn=sum(
            int(r["hit"] and r["first_hand_z"] >= 0.18 and r["first_jaw"] <= 0.2) for r in rows
        ),
        first_hit_within_10=sum(int(r["hit"] and r["first_gap_mm"] <= 10.0) for r in rows),
        median_gap_mm=float(np.median(col("gap_max_mm"))),
        worst_gap_mm=float(col("gap_max_mm").max()),
        p95_gap_mm=float(np.percentile(col("gap_max_mm"), 95)),
        median_scans=float(np.median(col("images"))),
        failed_seeds=[r["seed"] for r in rows if not r["pass10"]],
    )
    if "delayed" in rows[0]:
        answer.update(
            delay_matches=sum(r["delayed"] == (r["condition"] in ("lag", "combined")) for r in rows)
        )
    return answer


def contrast(pairs):
    """Within a task, resample initial poses. Keep perturbations together."""

    def values(mode, key):
        return np.asarray([[r[key] for r in p[mode]["outcomes"]] for p in pairs], float)

    n = len(pairs[0]["fiber"]["outcomes"]) // 5
    rng = np.random.default_rng(44673)
    ids = rng.integers(n, size=(20000, 5, n))

    def ci(diff):
        d = diff.mean(0).reshape(5, n)
        draw = d[np.arange(5)[None, :, None], ids].mean((1, 2))
        return [float(v) for v in np.quantile(draw, [0.025, 0.975])]

    a, b = values("fiber", "steps"), values("linear", "steps")
    x, y = values("fiber", "pass10"), values("linear", "pass10")
    return dict(
        starts=5 * n,
        conditions=len(pairs),
        success_fiber=int(x.sum()),
        success_linear=int(y.sum()),
        faster=int((a < b).sum()),
        equal=int((a == b).sum()),
        slower=int((a > b).sum()),
        mean_fiber=float(a.mean()),
        mean_linear=float(b.mean()),
        saved_steps=float((b - a).mean()),
        ci95_saved=ci(b - a),
        percent_of_linear_saved=float(100 * (1 - a.mean() / b.mean())),
        first_only=int((x > y).sum()),
        second_only=int((x < y).sum()),
        all_conditions_pass_fiber=int(x.min(0).sum()),
        all_conditions_pass_linear=int(y.min(0).sum()),
    )


def summarize(split, count, version, conditions=None):
    paired = count == 4 or split == "check"
    conditions = conditions or (
        CONDITIONS if count == 4 else (["clean"] if split == "dev" else ["clean", "combined"])
    )
    by_condition = {}
    pairs = []
    starts = None
    for cond in conditions:
        modes = ["fiber", "linear"] if paired else ["fiber"]
        pair = {m: verify(split, count, version, m, cond) for m in modes}
        rec = {}
        for mode, file in pair.items():
            assert all(
                file["policy"][k] == pair["fiber"]["policy"][k]
                for k in ("vision_sha", "dynamics_sha", "arm", "goal_xyz")
            )
            rows = file["outcomes"]
            common = [(r["seed"], r["task"], r["direction"], r["initial"], r["goal"]) for r in rows]
            if starts is None:
                starts = common
            assert common == starts, (split, count, version, mode, cond)
            rec[mode] = metrics(rows)
        if paired:
            rec["contrast"] = contrast([pair])
            pairs.append(pair)
        by_condition[cond] = rec
    out = dict(
        split=split,
        count=count,
        version=version,
        conditions=by_condition,
        unique_starts=len(starts),
    )
    if paired:
        out["pooled"] = contrast(pairs)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = [summarize(*s) for s in SPECS]
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    for r in report:
        print(
            r["split"],
            r["count"],
            r["version"],
            {
                k: (d["fiber"]["pass10"], d.get("linear", {}).get("pass10"))
                for k, d in r["conditions"].items()
            },
        )
        if "pooled" in r:
            print(r["pooled"])
