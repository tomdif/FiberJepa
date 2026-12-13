"""Regrade numeric traces, check the frozen registry and reproduce paired statistics.

Requires only NumPy and the standard library. No simulator or neural checkpoint
is read here. The optional full audit also compares the published model manifests.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.replication.analyze import HASH, RUN, regrade, rows, visualize
from experiments.replication.analyze import lock as parent_lock
from experiments.replication.design import COUNT, GROUPS
from experiments.replication.design import ROOT as PREVIOUS
from experiments.replication.statistics import size
from experiments.transfer.design import SEEDS, STEPS, Body, wrap
from experiments.transfer.records import read, require, sha

from .design import LOCK, PANELS, PLAY, ROOT, index, key, load, weights
from .statistics import describe

REGISTERED = "766689c7e7aa9087ead77a68322127050ba343e0ac4acc80b2b6209247b66f72"
MANIFESTS = Path("benchmarks/artifacts")
OBSERVATIONS = [
    "pair",
    "task",
    "fit_ok",
    *[f"h{i}{j}" for i in range(3) for j in range(3)],
    *[
        f"{kind}_{which}_{d}"
        for kind in ("old", "new")
        for which in ("start", "goal")
        for d in ("px", "py", "cx", "cy", "cos", "sin")
    ],
    "axis_x",
    "axis_y",
    *[f"box{i}_{x}" for i in (0, 1) for x in ("x", "y", "rx", "ry")],
    "residual",
]


def registry(archive=True):
    parent_lock()
    require(sha(LOCK) == REGISTERED, "Wrong registration")
    spec = read(LOCK)
    when = datetime.fromisoformat(spec.pop("utc"))
    models = spec.pop("models")
    data = spec.pop("training")
    require(spec == index(), "Trial definition or sources changed")
    require(
        set(models) == {str(weights(f, s)) for f in PLAY for s in SEEDS}, "Unexpected model set"
    )
    if archive:
        meta = read(MANIFESTS / "contour-models.json")["files"]
        require(set(meta) == set(models), "Missing models")
        require(all(v["sha256"] == meta[k]["sha256"] for k, v in models.items()), "Model hashes")
        play = read(MANIFESTS / "contour-play.json")["files"]
        for source in ("fixed", "varied"):
            require(
                play[f"data/contour/{source}/play.json"]["sha256"] == data[source], "Training data"
            )
    return when


def score_fields(panel):
    return [
        "pair",
        "task",
        "seed",
        *[f"{arm}_{t}" for arm in PANELS[panel] for t in ("entry", "hold")],
    ]


def names(panel):
    return [f"{panel}{suffix}.csv" for suffix in ("", "-sensors", "-receipts")]


def from_trace(folder, tasks, body, legacy):
    receipt = folder / "receipt.json"
    log = read(receipt)
    path = folder / "trajectory.npz"
    name = folder.name
    require(log["key"] == name and log["registry"] == REGISTERED, name)
    require(log["replay"] is True and log["trajectory"] == sha(path), name)
    with np.load(path, allow_pickle=False) as arrays:
        r = dict(arrays)
    shapes = dict(
        actions=(STEPS, 2),
        pusher=(STEPS, 2),
        velocity=(STEPS, 2),
        pose=(STEPS, 3),
        observation=(STEPS, 6),
        cost=(STEPS,),
        brake=(STEPS,),
        goal=(6,),
        matrix=(3, 3),
        estimated=(),
    )
    if not legacy:
        shapes["geometry"] = (11,)
    require(set(r) == set(shapes), f"{name} keys")
    for field, tail in shapes.items():
        v = r[field]
        require(v.shape == (COUNT, *tail) and np.isfinite(v).all(), f"{name} {field}")
    require(r["brake"].dtype == r["estimated"].dtype == np.bool_, "Invalid flags")
    require(np.abs(r["actions"]).max() <= 1.0, name)
    entry, hit = regrade(tasks, body, r["pose"])
    require(
        dict(first=entry.tolist(), hold=hit.tolist(), solved=int((hit > 0).sum()))
        == log["outcome"],
        "Wrong grade",
    )
    identity, processed = log["raw"], log["processed"]
    values = np.stack([r["observation"][:, 0], r["goal"]], 1)
    row = [
        name,
        log["begin"],
        log["finish"],
        sha(receipt),
        log["trajectory"],
        *[identity[f] for f in ("start", "goal", "rng_before", "rng_after")],
        *[processed[f] for f in ("start", "goal", "matrix", "fallback")],
    ]
    return row, np.stack([entry, hit], 1), values, r["matrix"], r["estimated"], r.get("geometry")


def tabulate(panel, root, settings, tasks):
    streams = [io.StringIO() for _ in names(panel)]
    scores, sensors, runs = [csv.writer(s, lineterminator="\n") for s in streams]
    scores.writerow(score_fields(panel))
    sensors.writerow(OBSERVATIONS)
    runs.writerow(RUN)
    arms = PANELS[panel]
    for j, s in enumerate(settings):
        body = Body(**s["body"])
        obs = {}
        values = np.empty((COUNT, len(SEEDS), len(arms), 2), dtype=int)
        for i, seed in enumerate(SEEDS):
            for m, arm in enumerate(arms):
                tag = key(panel, j, arm, seed)
                row, res, z, h, ok, geo = from_trace(root / tag, tasks[j], body, arm == "legacy")
                runs.writerow(row)
                values[:, i, m] = res
                items = {"old" if arm == "legacy" else "new": z, "matrix": h, "ok": ok}
                if geo is not None:
                    items["geometry"] = geo
                for k, v in items.items():
                    require(np.array_equal(obs.setdefault(k, v), v), f"{tag} mismatch in {k}")
        for t in range(COUNT):
            sensors.writerow(
                [
                    j,
                    t,
                    int(obs["ok"][t]),
                    *[format(float(x), ".17g") for x in obs["matrix"][t].ravel()],
                    *[
                        format(float(x), ".9g")
                        for k in ("old", "new", "geometry")
                        for x in obs[k][t].ravel()
                    ],
                ]
            )
            for i, seed in enumerate(SEEDS):
                scores.writerow([j, t, seed, *values[t, i].ravel()])
    return {name: f.getvalue() for name, f in zip(names(panel), streams, strict=True)}


def decode(panel, tables):
    a, b, _ = names(panel)
    header = score_fields(panel)
    score = rows(tables[a], header)
    sensor = rows(tables[b], OBSERVATIONS)
    shape = (GROUPS, COUNT)
    outcomes = np.empty((*shape, len(SEEDS), len(PANELS[panel]), 2), dtype=int)
    z = np.empty((*shape, 2, 2, 6), dtype=np.float32)
    geo = np.empty((*shape, 11), dtype=np.float32)
    h = np.empty((*shape, 3, 3))
    ok = np.zeros(shape, dtype=bool)
    for j, t in itertools.product(range(GROUPS), range(COUNT)):
        row = next(sensor)
        require(
            len(row) == len(OBSERVATIONS) and row[:2] == [str(j), str(t)] and row[2] in ("0", "1"),
            "Sensor record",
        )
        ok[j, t] = bool(int(row[2]))
        h[j, t] = np.array(row[3:12], dtype=float).reshape(3, 3)
        z[j, t] = np.array(row[12:36], dtype=np.float32).reshape(2, 2, 6)
        geo[j, t] = row[36:]
        for i, seed in enumerate(SEEDS):
            row = next(score)
            require(
                len(row) == len(header) and row[:3] == [str(j), str(t), str(seed)], "Trial order"
            )
            outcomes[j, t, i] = np.array(row[3:], dtype=int).reshape(-1, 2)
    require(next(sensor, None) is None and next(score, None) is None, "Additional records")
    require(all(np.isfinite(x).all() for x in (z, h, geo)), "Invalid measurement")
    require(np.all(geo[..., [4, 5, 8, 9]] > 0) and np.all(geo[..., 10] >= 0), "Invalid rectangles")
    require(np.allclose(geo[..., :2], z[:, :, 1, 1, 4:], atol=1e-5), "Wrong goal axis")
    return outcomes[..., 0], outcomes[..., 1], z, geo, h, ok


def receipts(panel, tables, time, h, ok, manifest=None):
    run = rows(tables[names(panel)[2]], RUN)
    shared = {}
    for j, seed, arm in itertools.product(range(GROUPS), SEEDS, PANELS[panel]):
        row = next(run)
        tag = key(panel, j, arm, seed)
        require(len(row) == len(RUN) and row[0] == tag, "Receipt order")
        require(
            time < datetime.fromisoformat(row[1]) <= datetime.fromisoformat(row[2]), "Timestamps"
        )
        require(all(HASH.fullmatch(x) for x in row[3:12]), "Digest format")
        require(shared.setdefault(j, row[5:]) == row[5:], "RGB or search streams differ")
        require(
            hashlib.sha256(h[j].astype("<f8").tobytes()).hexdigest() == row[11], "Board matrices"
        )
        require(int(row[12]) == int((~ok[j]).sum()), "Wrong number of fallbacks")
        if manifest is not None:
            for f, d in zip(("receipt.json", "trajectory.npz"), row[3:5], strict=True):
                require(manifest[f"results/contour/{tag}/{f}"]["sha256"] == d, tag)
    require(next(run, None) is None, "Extra receipts")
    for k in (0, 1, 2, 3, 4, 5):
        require(len({v[k] for v in shared.values()}) == GROUPS, "Repeated stream")


def perception(settings, tasks, z, geo, h, ok):
    # The original transform verifier names the two sensor slots raw and rectified.
    # Here both sensors operate on the aligned images.
    res = visualize(settings, tasks, z, h, ok)
    res["original_sensor"] = res.pop("raw")
    res["new_sensor"] = res.pop("rectified")
    truth = []
    for s in settings:
        b = Body(**s["body"])
        boxes = b.boxes.copy()
        boxes[:, :2] -= b.com
        truth.append(boxes * (224 / 512))
    # This post-score diagnostic serves both 60- and 240-pair studies.
    panel = (len(settings), COUNT)
    require(geo.shape[:2] == tasks.shape[:2] == panel, "Geometry panel dimensions")
    diff = geo[..., 2:10].astype(float).reshape(*panel, 2, 4) - np.array(truth)[:, None]
    axis = np.arctan2(geo[..., 1].astype(float), geo[..., 0].astype(float))
    turn = np.degrees(np.abs(wrap(axis - tasks[:, :, 1, 4])))
    res.update(
        median_box_mae_px=size(np.median(np.abs(diff).mean((2, 3)))),
        median_goal_axis_deg=size(np.median(turn)),
        goal_axis_over_20=int((turn > 20).sum()),
    )
    return res


def historical(hold):
    """Historical aligned Fiber used the same 2,400 tasks in the same order."""
    with (PREVIOUS / "trials.csv").open() as f:
        rows0 = [row for row in csv.DictReader(f) if row["input"] == "rectified"]
    old = np.array([int(row["fiber_hold"]) for row in rows0]).reshape(GROUPS, COUNT, len(SEEDS))
    require(int((old > 0).sum()) == 1454, "Historical total changed")
    w = hold[..., PANELS["prior"].index("legacy")]
    return dict(
        historical=1454,
        rerun=int((w > 0).sum()),
        changed_hold_times=int((w != old).sum()),
        changed_success=int(((w > 0) != (old > 0)).sum()),
    )


def check(folder=ROOT, traces=None, export=False):
    require(not export or traces is not None, "Supply raw traces for export")
    when = registry(archive=not export)
    manifest = None if export else read(MANIFESTS / "contour-runs.json")["files"]
    if manifest is not None:
        require(
            len(manifest) == 2 * GROUPS * len(SEEDS) * sum(map(len, PANELS.values())),
            "Payload count",
        )
    summary = {"lock": REGISTERED}
    files = {}
    for panel in PANELS:
        settings, tasks = load(panel)
        tables = (
            tabulate(panel, traces, settings, tasks)
            if traces
            else {p: (folder / p).read_text() for p in names(panel)}
        )
        entry, hold, z, geo, h, ok = decode(panel, tables)
        receipts(panel, tables, when, h, ok, manifest)
        report = describe(panel, entry, hold)
        report["sensors"] = perception(settings, tasks, z, geo, h, ok)
        if panel == "prior":
            report["historical"] = historical(hold)
        files.update(tables)
        summary[panel] = report
    files["summary.json"] = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if export:
        folder.mkdir(parents=True, exist_ok=True)
        require(not any((folder / f).exists() for f in files), "Use an empty output directory")
    for f, body in files.items():
        if export:
            with (folder / f).open("x", newline="") as out:
                out.write(body)
        else:
            require((folder / f).read_text() == body, f"Mismatch in {f}")
    for panel in PANELS:
        values = summary[panel]
        print(panel, values["trials"], {k: v["solved"] for k, v in values["arms"].items()})
        for v in values.get("contrasts", []):
            print(v["left"], "minus", v["right"], v["points"], v["interval_pp"])
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, help="Also regrade the original trajectory files")
    p.add_argument("--out", type=Path, help="Export raw grades and summaries to an empty directory")
    a = p.parse_args()
    check(a.out or ROOT, a.traces, a.out is not None)
