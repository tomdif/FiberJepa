"""Reconstruct the paired replication including holds, camera fits and sensor errors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.transfer.design import (
    ANGLE,
    HOLD,
    METHODS,
    POSITION,
    SEEDS,
    STEPS,
    Body,
    Camera,
    attainment,
    wrap,
)
from experiments.transfer.records import inputs, read, require, sha

from .design import COUNT, GROUPS, LOCK, MODES, PARENT, ROOT, cell, errors, generate, index, load
from .rectify import NOMINAL, SIZE, project
from .statistics import SHAPE, describe, size

REGISTERED = "fecc65f9a74732dc6f9a59f631f6f24b0616099e7d0211d1f34dc30392389095"
ARCHIVE = "benchmarks/artifacts/replication-runs.json"
HEADER = [
    "pair",
    "task",
    "seed",
    "input",
    *[f"{m}_{k}" for m in METHODS for k in ("entry", "hold")],
]
VISUAL = [
    "pair",
    "task",
    "fit_ok",
    *[f"h{i}{j}" for i in range(3) for j in range(3)],
    *[
        f"{m}_{t}_{k}"
        for m in MODES
        for t in ("start", "goal")
        for k in ("px", "py", "cx", "cy", "cos", "sin")
    ],
]
RUN = [
    "cell",
    "start_utc",
    "end_utc",
    "receipt_sha256",
    "trajectory_sha256",
    "start",
    "goal",
    "rng_before",
    "rng_after",
    "input_start",
    "input_goal",
    "matrix",
    "fallback",
]
FILES = ["trials.csv", "observations.csv", "receipts.csv"]
HASH = re.compile(r"[a-f0-9]{64}")


def lock():
    require(sha(LOCK) == REGISTERED, "Changed replication registration")
    source = read(PARENT)
    source.pop("utc")
    require(source == inputs(), "Parent sources differ")
    specs = read(LOCK)
    timestamp = datetime.fromisoformat(specs.pop("utc"))
    require(specs == index(), "Sources or conditions changed")
    settings, tables = load()
    s, t = generate()
    require(s == settings and np.array_equal(t, tables), "Sample generation mismatch")
    return timestamp, settings, tables


def regrade(tasks, body, values):
    distance, angle = errors(tasks, body, values)
    entry, hit = attainment(distance, angle)
    valid = (distance <= POSITION) & (angle <= ANGLE)
    sums = np.cumsum(np.pad(valid.astype(int), ((0, 0), (1, 0))), axis=1)
    windows = sums[:, HOLD:] - sums[:, :-HOLD]
    claimed = np.where((windows == HOLD).any(1), (windows == HOLD).argmax(1) + HOLD, -1)
    require(np.array_equal(claimed, hit), "Inconsistent hold")
    return entry, hit


def from_trace(folder, tasks, body, mode):
    receipt = folder / "receipt.json"
    log = read(receipt)
    data = folder / "trajectory.npz"
    name = folder.name
    require(log["registry"] == REGISTERED and log["key"] == name, name)
    require(log["replay"] is True and sha(data) == log["trajectory"], name)
    shapes = dict(
        actions=(STEPS, 2),
        pusher=(STEPS, 2),
        velocity=(STEPS, 2),
        pose=(STEPS, 3),
        observation=(STEPS, 6),
        cost=(STEPS,),
        brake=(STEPS,),
        goal=(6,),
    )
    if mode == "rectified":
        shapes.update(matrix=(3, 3), estimated=())
    with np.load(data, allow_pickle=False) as arrays:
        record = dict(arrays)
    require(set(record) == set(shapes), name)
    for field, tail in shapes.items():
        v = record[field]
        require(v.shape == (COUNT, *tail) and np.isfinite(v).all(), f"{name} {field}")
    require(np.abs(record["actions"]).max() <= 1 and record["brake"].dtype == np.bool_, name)
    entry, hit = regrade(tasks, body, record["pose"])
    require(
        dict(first=entry.tolist(), hold=hit.tolist(), solved=int((hit > 0).sum()))
        == log["outcome"],
        name,
    )
    p = log["processed"]
    obs = np.stack([record["observation"][:, 0], record["goal"]], axis=1)
    if mode == "rectified":
        ok = record["estimated"]
        require(ok.dtype == np.bool_ and int((~ok).sum()) == p["fallback"], f"{name} fallback")
        require(hashlib.sha256(record["matrix"].tobytes()).hexdigest() == p["matrix"], name)
    raw = log["raw"]
    row = [
        name,
        log["begin"],
        log["finish"],
        sha(receipt),
        log["trajectory"],
        *[raw[k] for k in ("start", "goal", "rng_before", "rng_after")],
        p["start"],
        p["goal"],
        p.get("matrix", ""),
        p.get("fallback", ""),
    ]
    return row, entry, hit, obs, record.get("matrix"), record.get("estimated")


def tabulate(root, settings, tasks):
    streams = [io.StringIO() for _ in FILES]
    scores, visual, run = [csv.writer(s, lineterminator="\n") for s in streams]
    scores.writerow(HEADER)
    visual.writerow(VISUAL)
    run.writerow(RUN)
    for j, setting in enumerate(settings):
        body = Body(**setting["body"])
        estimates = {}
        matrix = None
        ok = None
        values = np.empty((COUNT, len(SEEDS), len(MODES), len(METHODS), 2), dtype=int)
        for i, k, l in itertools.product(range(len(SEEDS)), range(len(MODES)), range(len(METHODS))):
            mode = MODES[k]
            tag = cell(j, mode, METHODS[l], SEEDS[i])
            row, entry, hit, z, h, valid = from_trace(root / tag, tasks[j], body, mode)
            run.writerow(row)
            values[:, i, k, l, 0] = entry
            values[:, i, k, l, 1] = hit
            require(
                np.array_equal(estimates.setdefault(mode, z), z), f"Different measurements on {tag}"
            )
            if h is not None:
                if matrix is None:
                    matrix, ok = h, valid
                require(
                    np.array_equal(h, matrix) and np.array_equal(ok, valid),
                    f"Different calibration on {tag}",
                )
        for a in range(COUNT):
            visual.writerow(
                [
                    j,
                    a,
                    int(ok[a]),
                    *[format(x, ".17g") for x in matrix[a].ravel()],
                    *[format(float(x), ".9g") for m in MODES for x in estimates[m][a].ravel()],
                ]
            )
            for i, seed in enumerate(SEEDS):
                for k, mode in enumerate(MODES):
                    scores.writerow([j, a, seed, mode, *values[a, i, k].ravel()])
    return {name: stream.getvalue() for name, stream in zip(FILES, streams, strict=True)}


def rows(text, header):
    reader = csv.reader(io.StringIO(text))
    require(next(reader) == header, "Unexpected columns")
    return reader


def decode(tables):
    scores = rows(tables[FILES[0]], HEADER)
    visual = rows(tables[FILES[1]], VISUAL)
    outcomes = np.empty((*SHAPE, 2), dtype=int)
    obs = np.empty((GROUPS, COUNT, len(MODES), 2, 6), dtype=np.float32)
    matrices = np.empty((GROUPS, COUNT, 3, 3))
    ok = np.zeros((GROUPS, COUNT), dtype=bool)
    for j, t in itertools.product(range(GROUPS), range(COUNT)):
        row = next(visual)
        require(row[:2] == [str(j), str(t)] and row[2] in ("0", "1"), "Observation order")
        ok[j, t] = row[2] == "1"
        matrices[j, t] = np.asarray(row[3:12], dtype=float).reshape(3, 3)
        obs[j, t] = np.asarray(row[12:], dtype=np.float32).reshape(len(MODES), 2, 6)
        for i, seed in enumerate(SEEDS):
            for k, mode in enumerate(MODES):
                row = next(scores)
                require(row[:4] == [str(j), str(t), str(seed), mode], "Incorrect pairing")
                outcomes[j, t, i, k] = np.asarray(row[4:], dtype=int).reshape(len(METHODS), 2)
    require(next(visual, None) is None and next(scores, None) is None, "Unexpected rows")
    require(np.isfinite(obs).all() and np.isfinite(matrices).all(), "Nonfinite measurement")
    require(np.allclose(np.linalg.norm(obs[..., 4:], axis=-1), 1, atol=1e-6), "Angle normalization")
    require(np.all(matrices[~ok] == np.eye(3)), "Fallback must be identity")
    return outcomes[..., 0], outcomes[..., 1], obs.astype(float), matrices, ok


def verify_rows(tables, stamp, matrices, ok, manifest=None):
    reader = rows(tables[FILES[2]], RUN)
    matched = {}
    processed = {}
    for j, seed, mode, method in itertools.product(range(GROUPS), SEEDS, MODES, METHODS):
        row = next(reader)
        tag = cell(j, mode, method, seed)
        require(len(row) == len(RUN) and row[0] == tag, "Receipt order")
        require(
            stamp < datetime.fromisoformat(row[1]) <= datetime.fromisoformat(row[2]), "Timestamp"
        )
        require(all(HASH.fullmatch(x) for x in row[3:11]), "Malformed digest")
        require(matched.setdefault(j, row[5:9]) == row[5:9], "Raw images or random stream differ")
        require(processed.setdefault((j, mode), row[9:]) == row[9:], "Adjusted images differ")
        if mode == "raw":
            require(row[9:] == row[5:7] + ["", ""], "Raw images should match")
        else:
            require(
                hashlib.sha256(matrices[j].astype("<f8").tobytes()).hexdigest() == row[11],
                "Calibration integrity",
            )
            require(int(row[12]) == int((~ok[j]).sum()), "Fallback record")
        if manifest:
            for n, checksum in zip(("receipt.json", "trajectory.npz"), row[3:5], strict=True):
                require(manifest[f"results/replication/{tag}/{n}"]["sha256"] == checksum, tag)
    require(next(reader, None) is None, "Extra run log")
    require(len(set(r[0] for r in matched.values())) == GROUPS, "Repeated source images")
    require(len(set(r[2] for r in matched.values())) == GROUPS, "Repeated random streams")


def visualize(settings, tasks, z, matrices, ok):
    table = tasks.astype(float)
    baseline = (NOMINAL + 1) * 256 - 0.5
    discrepancies = []
    for j, s in enumerate(settings):
        camera = Camera(**s["camera"])
        truth = (camera.project(baseline) + 0.5) * SIZE / 512 - 0.5
        measured = np.stack([(project(h, NOMINAL) + 1) * SIZE / 2 - 0.5 for h in matrices[j]])
        discrepancies.extend(np.linalg.norm(measured - truth, axis=-1).ravel())
    results = {
        "fitted": int(ok.sum()),
        "fallback": int((~ok).sum()),
        "corners": len(discrepancies),
        "median_corner_px": size(np.median(discrepancies)),
        "max_corner_px": size(np.max(discrepancies)),
    }
    truth = table[:, :, 1, 2:] - table[:, :, 0, 2:]
    for k, mode in enumerate(MODES):
        uv = z[:, :, k]
        estimate = (uv[:, :, 1, 2:4] - uv[:, :, 0, 2:4]) * 512 / SIZE
        theta = np.arctan2(uv[..., 5], uv[..., 4])
        position = np.linalg.norm(estimate - truth[..., :2], axis=-1)
        angle = np.abs(np.rad2deg(wrap(theta[:, :, 1] - theta[:, :, 0] - truth[..., 2])))
        results[mode] = dict(
            median_translation_px=size(np.median(position)),
            median_angle_deg=size(np.median(angle)),
            translation_over_20=int((position > 20).sum()),
            angle_over_20=int((angle > 20).sum()),
        )
    return results


def check(directory=ROOT, root=None, export=False):
    timestamp, settings, tasks = lock()
    if export and not root:
        raise ValueError("Supply the archive with --traces")
    tables = (
        tabulate(root, settings, tasks)
        if root
        else {name: (directory / name).read_text() for name in FILES}
    )
    entry, hit, obs, matrices, ok = decode(tables)
    manifest = read(ARCHIVE)["files"] if not export and Path(ARCHIVE).is_file() else None
    verify_rows(tables, timestamp, matrices, ok, manifest)
    report = describe(entry, hit)
    report.update(lock=REGISTERED, visual=visualize(settings, tasks, obs, matrices, ok))
    tables["summary.json"] = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if export:
        directory.mkdir(exist_ok=True, parents=True)
        require(not any((directory / n).exists() for n in tables), "Use new output files")
    for name, data in tables.items():
        if export:
            with (directory / name).open("x", newline="") as f:
                f.write(data)
        else:
            require((directory / name).read_text() == data, f"{name} is inconsistent")
    print(f"Verified {report['trials']} trials from {report['pairs']} paired shapes and views")
    for mode, values in report["arms"].items():
        print(mode, {m: x["solved"] for m, x in values.items()}, "of", values["fiber"]["n"])
    for item in report["contrasts"]:
        print(item["left"], "minus", item["right"], item["points"], item["interval_pp"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, help="Recheck raw records from results/replication")
    p.add_argument("--out", type=Path, help="Write new summaries to an empty directory")
    a = p.parse_args()
    check(a.out or ROOT, a.traces, a.out is not None)
