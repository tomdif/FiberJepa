"""Audit DROID archived action sequences and reproduce clip and group scores."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from fiber.trajectory import gated, groups, metrics, straight

HERE = Path("benchmarks/droid")
BASE = Path("results/droid/panel")
FITS = (1, 1000, 10000)
ARMS = ("full", "straight", "aligned", "gated")
REGISTRY = "1cb7d07ff6fda31a37e2f0f77b48ea336f7eaebdbfef97b72ac68e00ca40fdf0"
TAGS = {0: "uniform", 1: "grasp", 4: "curated"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def lock():
    path = HERE / "lock.json"
    check(sha(path) == REGISTRY, "Different pre-evaluation record")
    info = json.loads(path.read_text())
    for file, key in info["source"].items():
        check(sha(Path(file)) == key, file)
    weights = json.loads(Path("benchmarks/artifacts/droid-models.json").read_text())["files"]
    for m in info["models"] + [info["motion"]]:
        check(weights[m["path"]]["sha256"] == m["sha256"], m["path"])
    planned = np.random.default_rng(932835).permutation(74896)
    sets = {"dev": planned[:1536], "confirm": planned[1536:3072], "train": planned[3072:]}
    for name, ids in sets.items():
        key = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
        check(key == info["splits"][name]["membership_sha256"], "Partition changed")
    return sets


def verify_group(actual, expected):
    check(actual.keys() == expected.keys(), "Different metrics")
    for k, v in actual.items():
        w = expected[k]
        check(
            v is w
            or (v is not None and w is not None and np.isclose(v, w, rtol=1e-7, atol=1.0e-9)),
            k,
        )


def robust_score(x):
    valid = np.isfinite(x)
    return float(np.mean(x[valid])) if np.any(valid) else None


def per_group(ids, p, details):
    out = {}
    for code in np.unique(ids[:, 2]):
        use = ids[:, 2] == code
        first = details["full_1"]
        r = first["floor"][use]
        part = dict(
            n=int(use.sum()),
            defined=int((r > 1.0e-9).sum()),
            stationary=int((r <= 1.0e-9).sum()),
            below_5mm=int((r < 0.005).sum()),
            gated=int((p[use] < 0.5).sum()),
            smallest_motion_m=round(float(np.min(r)), 10),
            arms={},
        )
        for arm in ARMS:
            m = [details[f"{arm}_{s}"] for s in FITS]
            skills = np.stack([v["skill"][use] for v in m])

            def avg(k):
                return np.stack([v[k][use] for v in m]).mean(0)

            dist = avg("frechet")
            wins = np.stack([v["skill"][use] > 0 for v in m])
            full = np.stack([details[f"full_{s}"]["skill"][use] for s in FITS]).mean(0)
            by_clip = skills.mean(0)
            v = by_clip[np.isfinite(by_clip)]
            part["arms"][arm] = dict(
                mean=robust_score(skills),
                fits=[robust_score(x) for x in skills],
                median_of_fit_averaged_scores=float(np.median(v)),
                normalized=float(1.0 - dist.sum() / r.sum()),
                distance_m=float(dist.mean()),
                end_l1_m=float(avg("end_l1").mean()),
                positive_fit_trials=int(wins.sum()),
                positive_mean_clips=int((by_clip > 0).sum()),
                full_higher=int((full > by_clip).sum()),
                full_lower=int((full < by_clip).sum()),
                sensitivity_R_at_least_5mm=robust_score(skills[:, r >= 0.005]),
                minimum_mean_score=float(v.min()),
            )
        out[TAGS[code]] = part
    return out


def quant(x):
    if isinstance(x, dict):
        return {k: quant(v) for k, v in x.items()}
    if isinstance(x, list):
        return [quant(v) for v in x]
    if isinstance(x, float):
        return round(x, 9)
    return x


def grade(root):
    partitions = lock()
    inventory = json.loads(Path("benchmarks/artifacts/droid-runs.json").read_text())["files"]
    for name, meta in inventory.items():
        file = root / Path(name).relative_to(BASE)
        check(sha(file) == meta["sha256"], name)
    report = {}
    columns = [
        "split",
        "sample",
        "episode",
        "index",
        "motion_probability",
        "floor_m",
        *[f"{a}_{s}" for a in ARMS for s in FITS],
    ]
    clips = io.StringIO()
    writer = csv.writer(clips, lineterminator="\n")
    writer.writerow(columns)
    for split in ("curated", "confirm", "dev"):
        path = root / split
        info = json.loads((path / "outcomes.json").read_text())
        check(info["split"] == split and info["lock"] == REGISTRY, "Scoring identity")
        check(sha(path / "paths.npz") == info["sha256"], "Action payload")
        with np.load(path / "paths.npz", allow_pickle=False) as f:
            data = dict(f)
        ids, truth, p = data["ids"], data["truth"], data["probability"]
        check(ids.shape == (len(p), 5) and np.all(ids[:, 1] == 0), "Wrong view")
        check(len(np.unique(ids[:, [0, 2]], axis=0)) == len(ids), "Repeated source")
        if split == "curated":
            check(np.array_equal(ids[:, 0], np.arange(16)) and (ids[:, 2] == 4).all(), "Wrong clip")
        else:
            check(np.isin(ids[:, 0], partitions[split]).all(), "Episode leak")
            check(set(ids[:, 2]) == {0, 1}, "Unknown sampling")
            check(set(ids[ids[:, 2] == 1, 0]) <= set(ids[ids[:, 2] == 0, 0]), "Unpaired grasp")
        for seed in FITS:
            a = data[f"full_{seed}"]
            check(np.array_equal(straight(a), data[f"straight_{seed}"]), "Different line")
            check(np.array_equal(gated(a, p), data[f"gated_{seed}"]), "Different gate")
        records = {}
        for name in columns[6:]:
            stats = metrics(data[name], truth)
            logged = info["arms"][name]
            gr = groups(stats, ids)
            check(gr.keys() == logged["groups"].keys(), "Window labels")
            for key, v in gr.items():
                verify_group(v, logged["groups"][key])
            if split == "curated":
                for key, field in [("skill", "skill"), ("floor", "floor"), ("frechet", "model")]:
                    actual = [r["frechet/" + field] for r in logged["official"]]
                    check(
                        np.allclose(stats[key], actual, rtol=1e-9, atol=1e-9), "Upstream mismatch"
                    )
            records[name] = stats
        report[split] = per_group(ids, p, records)
        for j, row in enumerate(ids):

            def dec(x):
                return format(float(x), ".12g") if np.isfinite(x) else ""

            writer.writerow(
                [
                    split,
                    TAGS[row[2]],
                    row[0],
                    row[3],
                    dec(p[j]),
                    dec(stats["floor"][j]),
                    *[dec(records[k]["skill"][j]) for k in columns[6:]],
                ]
            )
    return quant(report), clips.getvalue()


def run(root=None, create=False):
    path = HERE / "summary.json"
    csvfile = HERE / "windows.csv"
    lock()
    if root is not None:
        report, table = grade(root)
        report["windows_sha256"] = hashlib.sha256(table.encode()).hexdigest()
        if create:
            with csvfile.open("x", newline="") as f:
                f.write(table)
            with path.open("x") as f:
                f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        check(report == json.loads(path.read_text()), "Changed summary")
    report = json.loads(path.read_text())
    check(sha(csvfile) == report["windows_sha256"], "Clip records")
    with csvfile.open() as f:
        rows = list(csv.DictReader(f))
    total = 0
    for split in ("curated", "confirm", "dev"):
        for group, m in report[split].items():
            trials = [r for r in rows if r["split"] == split and r["sample"] == group]
            total += len(trials)
            check(
                len(trials) == m["n"] and len({x["episode"] for x in trials}) == len(trials),
                "Wrong size",
            )
            r = np.array([float(x["floor_m"]) for x in trials])
            for arm in ARMS:
                scores = np.asarray(
                    [[float(x[f"{arm}_{s}"] or "nan") for x in trials] for s in FITS]
                )
                item = m["arms"][arm]
                check(np.isclose(robust_score(scores), item["mean"], rtol=1e-8), "Primary mean")
                check(
                    np.isclose(np.nanmedian(scores.mean(0)), item["median_of_fit_averaged_scores"]),
                    "Median",
                )
                check(np.isclose((scores.mean(0) @ r) / r.sum(), item["normalized"]), "Normalized")
                check(np.allclose(np.nanmean(scores, axis=1), item["fits"]), "Fits")
                check(np.sum(scores > 0) == item["positive_fit_trials"], "Positive scores")
            print(split, group, len(trials), *(round(m["arms"][a]["mean"], 5) for a in ARMS))
    check(total == len(rows), "Unexpected record")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--traces", type=Path)
    p.add_argument("--create", action="store_true")
    a = p.parse_args()
    run(a.traces, a.create)
