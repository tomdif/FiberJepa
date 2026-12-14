"""Audit sparse image-control streams, paired starts, errors and independent replays."""

from __future__ import annotations

import argparse
import csv
import json

import cv2
import numpy as np

from . import analysis as stats
from . import cameras, chunk_report, kinetic_study, reference, score_sites, sight, trial, visual
from . import protocol as p
from . import visual_study as src
from .recovery_report import wilson

ORDERS = ("group", "task", "index", "reset", "start", "cubes")


def errors(x, sites):
    j = x["selected"]
    k = np.arange(len(j))
    pred = x["estimates"]
    measured = x["actual"] * 0.1 + visual.ORIGIN
    scene = np.linalg.norm(pred[:, :, :3] - measured, axis=2) * 1000
    chosen = scene[k, j]
    goal = np.linalg.norm(x["issued_goal"] - x["goal"], axis=1) * 100
    terminal = np.linalg.norm(p.positions(x["end"]) * 0.1 + visual.ORIGIN - sites, axis=1) * 1000
    return dict(goal=goal, scene=scene.ravel(), chosen=chosen, terminal=terminal)


def rounded(x):
    return round(float(x), 6)


def record(n, m, g, t, i, tape, start, targets=None):
    x = tape
    if targets is None:
        targets = score_sites.sites(n)[int(x["seed"]), start]
    settle = np.linalg.norm(x["goal"] * 0.1 + visual.ORIGIN - targets, axis=1) * 1000
    v = errors(x, targets)
    goal, scene, chosen, final = v.values()
    selected = x["selected"]
    scores = x["estimates"][np.arange(len(selected)), selected, 4]
    solved = int(x["solved"])
    count = int(x["length"])
    # A settled goal observation can be below the actual scoring site.
    p.check(bool(final.max() <= 40.0) == bool(solved), "Bad endpoint")
    row = dict(
        method=m,
        cubes=n,
        task=t,
        group=g,
        index=i,
        reset=int(x["seed"]),
        start=start,
        solved=solved,
        commands=count,
        half=int(solved and 2 * count <= p.CAP[n]),
        queries=int(x["queries"]),
        scans=int(x["reads"]),
        misses=int(x["misses"]),
        fallback=int((x["estimates"][:, :, 4] == 0).sum()),
        fallback_selected=int((scores == 0).sum()),
        inferred_selected=int((scores < 0).sum()),
        max_goal_mm=rounded(goal.max()),
        worst_goal=int(np.argmax(goal)),
        max_selected_mm=rounded(chosen.max()),
        worst_selected=int(selected[np.argmax(chosen)]),
        worst_scan=int(x["scan"][np.argmax(chosen)]) * src.K,
        max_scene_mm=rounded(scene.max()),
        max_final_mm=rounded(final.max()),
        worst_final=int(np.argmax(final)),
        selected_over_10mm=int((chosen > 10).sum()),
        placed=int((final <= 40).sum()),
        settled_shift_mm=rounded(settle.max()),
    )
    return row, v


def images(n, t, x):
    """Cross-check every released strip against its hash and original optical estimate."""
    directory = src.ROOT / f"cube{n}" / "frames" / f"task{t}"
    frames = [x["target_rgb"], *x["rgb"]]
    expected = [directory / f"{i:03}.png" for i in range(len(frames))]
    p.check(sorted(directory.glob("*.png")) == expected, "Missing or additional example")
    memory = None
    files = []
    for i, (file, h) in enumerate(zip(expected, frames, strict=True)):
        y = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        side = cameras.SIDE
        p.check(
            y is not None and y.shape == (4 * side, side, 3) and y.dtype == np.uint8, "PNG layout"
        )
        views = y[:, :, ::-1].copy().reshape(4, side, side, 3)
        np.testing.assert_array_equal(src.hashes(views), h)
        pred = sight.detect(views, n, memory)
        if i:
            np.testing.assert_allclose(pred, x["estimates"][i - 1], atol=1e-4, rtol=1e-5)
            memory = pred
        else:
            np.testing.assert_allclose(
                (pred[:, :3] - visual.ORIGIN) * 10, x["issued_goal"], atol=1e-4, rtol=0
            )
        files.append(p.digest(file))
    return files


def batches(n, m):
    rows = []
    traces = []
    replays = []
    built = []
    strips = {}
    initial = []
    fill = src.hashes(np.zeros((4, cameras.SIDE, cameras.SIDE, 3), np.uint8))
    for t in range(1, 6):
        for g in p.GROUPS:
            key = m, n, g, t
            d = src.read(key)
            _, h, a, r = src.paths(*key)
            stamp = src.stamp(d, h)
            p.check(json.loads(a.read_text()) == stamp, "Physics replay")
            replays.append(p.digest(a))
            if g == p.GROUPS[0]:
                expected = dict(stamp, plans=p.key(d["chunks"], d["estimates"], d["issued_goal"]))
                p.check(json.loads(r.read_text()) == expected, "Policy reconstruction")
                built.append(p.digest(r))
            if m == "two":
                for z in (d["target_rgb"], d["rgb"]):
                    np.testing.assert_array_equal(
                        z[:, 1::2], np.broadcast_to(fill[1::2], z[:, 1::2].shape)
                    )
            for i, (x, start) in enumerate(zip(src.unpack(d), trial.identities(d), strict=True)):
                if m == "pictures" and g == p.GROUPS[0] and i == 0:
                    strips[str(t)] = images(n, t, x)
                row, v = record(n, m, g, t, i, x, start)
                rows.append(row)
                traces.append(v)
                initial.append((x["target_rgb"], x["rgb"][0]))
    p.check(
        len(set(replays)) == 40
        and len(set(built)) == 5
        and len(set(r["start"] for r in rows)) == len(rows) == 400,
        "Coverage",
    )
    return (
        rows,
        traces,
        np.stack(initial),
        dict(replays=replays, reconstructed=built, examples=strips),
    )


def baseline(n):
    path = reference.DIR / f"kinetic{n}.csv"
    j = json.loads(path.with_suffix(".json").read_text())
    with path.open() as f:
        rows = [
            {k: v if k in ("method", "start") else int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
            if r["method"] == "joint"
        ]
    p.check(
        j["lock"] == p.digest(kinetic_study.LOCK)
        and len(rows) == 400
        and chunk_report.totals(rows) == j["models"]["joint"]["all"],
        "State data",
    )
    return rows, p.digest(path)


def compare(a, b):
    p.check(all([x[k] for x in a] == [x[k] for x in b] for k in ORDERS), "Not paired")
    out = stats.contrast(a, b)
    out["only_pictures"] = out.pop("only_fiber")
    return out


def metrics(x):
    return dict(
        count=len(x),
        mean=rounded(x.mean()),
        median=rounded(np.median(x)),
        p95=rounded(np.quantile(x, 0.95)),
        maximum=rounded(x.max()),
        over_10=int((x > 10).sum()),
        over_40=int((x > 40).sum()),
    )


def scores(rows, traces=None):
    sums = {k: sum(r[k] for r in rows) for k in ("solved", "commands", "half", "queries", "misses")}
    d = dict(n=len(rows), **sums, wilson_pct=wilson(sums["solved"], len(rows)))
    if traces is not None:
        for k in ("fallback", "fallback_selected", "scans", "inferred_selected"):
            d[k] = sum(r[k] for r in rows)
        d["mm"] = {k: metrics(np.concatenate([v[k] for v in traces])) for k in traces[0]}
        failures = [r for r in rows if not r["solved"]]

        def pattern(data):
            return [
                sum(
                    (r["max_goal_mm"] > 10) == bool(i // 2)
                    and (r["max_selected_mm"] > 10) == bool(i % 2)
                    for r in data
                )
                for i in range(4)
            ]

        d["over_10mm_neither_selection_goal_both"] = dict(
            starts=pattern(rows), timeouts=pattern(failures)
        )
    return d


def report(n, write=False):
    cv2.setNumThreads(1)
    state, sha = baseline(n)
    meta = dict(
        cubes=n,
        cap=p.CAP[n],
        lock=src.verify(),
        state=sha,
        targets=p.digest(score_sites.path(n)),
        draws=stats.DRAWS,
        seed=stats.SEED,
        models={},
        vs={},
        receipts={},
    )
    data = {"state": state}
    raw = {"state": None}
    starts = {}
    for m in src.MODES:
        data[m], raw[m], starts[m], meta["receipts"][m] = batches(n, m)
    # Matched underlying starts, first camera exposures and photographic goals.
    np.testing.assert_array_equal(starts["pictures"][:, 1], starts["coordinates"][:, 1])
    np.testing.assert_array_equal(starts["pictures"][:, :, ::2], starts["two"][:, :, ::2])
    for m, rows in data.items():

        def subset(lo=0, hi=400, rows=rows, m=m):
            return scores(rows[lo:hi], raw[m][lo:hi] if m != "state" else None)

        meta["models"][m] = dict(
            all=subset(),
            tasks2to5=subset(80),
            by_task=[subset(j, j + 80) for j in range(0, 400, 80)],
        )
        print(
            n,
            m,
            *(
                meta["models"][m]["all"][k]
                for k in ("solved", "commands", "half", "queries", "misses")
            ),
        )
        if m != "pictures":
            p0 = data["pictures"]
            meta["vs"][m] = dict(all=compare(p0, rows), tasks2to5=compare(p0[80:], rows[80:]))
    if n == 16:
        a = meta["models"]["pictures"]["tasks2to5"]
        meta["primary"] = dict(
            solved=a["solved"],
            n=a["n"],
            wilson_pct=a["wilson_pct"],
            versus_state_pp=meta["vs"]["state"]["tasks2to5"]["success_points"],
        )
        print(meta["primary"])
    out = reference.DIR / f"cameras{n}"
    stats.save(
        out.with_suffix(".csv"), stats.csv_text([r for m in src.MODES for r in data[m]]), write
    )
    meta["trials"] = p.digest(out.with_suffix(".csv"))
    stats.save(out.with_suffix(".json"), meta, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("sizes", nargs="+", type=int, choices=src.SIZES)
    q.add_argument("--write", action="store_true")
    args = q.parse_args()
    for n in args.sizes:
        report(n, args.write)
