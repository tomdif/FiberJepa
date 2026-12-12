"""Score the trial matrix with a paired task bootstrap. Runs offline with NumPy."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from .design import (
    BODIES,
    BOOT_RNG,
    CAMERAS,
    DRAWS,
    HOLD,
    METHODS,
    SEEDS,
    STEPS,
    VIEWS,
    N,
    attainment,
    wrap,
)
from .records import (
    BASE,
    LOCK,
    conditions,
    inputs,
    key,
    load_cases,
    pose_errors,
    read,
    require,
    sha,
)

EXPECTED = "4e5a820b28ee1f48c3349ed1718e3bffbbd2357f365833cf6eb4df58b3a47ec9"
CELLS = [(body, view) for body in BODIES for view in VIEWS]
GROUPS = {
    "original": [0],
    "outline": [i for i, (b, c) in enumerate(CELLS) if b != "tee" and c == "original"],
    "camera": [i for i, (b, c) in enumerate(CELLS) if b == "tee" and c != "original"],
    "joint": [i for i, (b, c) in enumerate(CELLS) if b != "tee" and c != "original"],
}
SCORES = [
    "shape",
    "camera",
    "seed",
    "task",
    *[f"{m}_{k}" for m in METHODS for k in ("entry", "hold")],
]
OBS = [
    "shape",
    "camera",
    "task",
    *[f"{t}_{k}" for t in ("start", "goal") for k in ("px", "py", "cx", "cy", "cos", "sin")],
]
DIGEST = re.compile("[0-9a-f]{64}")


def check_lock():
    require(sha(LOCK) == EXPECTED, "Changed protocol registration")
    registered = read(LOCK)
    time = datetime.fromisoformat(registered.pop("utc"))
    require(registered == inputs(), "Sources or settings differ from the original registration")
    return time


def check_trace(root, tag, cases, body):
    """Recompute all grades from true poses. Independently test consecutive holds."""
    record = root / tag / "receipt.json"
    outcome = read(record)
    file = record.with_name("trajectory.npz")
    require(outcome["key"] == tag and outcome["registry"] == EXPECTED, f"Wrong metadata for {tag}")
    require(sha(file) == outcome["trajectory"] and outcome["replay"] is True, tag)
    with np.load(file, allow_pickle=False) as z:
        values = dict(z)
    arrays = dict(
        actions=(N, STEPS, 2),
        pusher=(N, STEPS, 2),
        velocity=(N, STEPS, 2),
        pose=(N, STEPS, 3),
        observation=(N, STEPS, 6),
        cost=(N, STEPS),
        brake=(N, STEPS),
        goal=(N, 6),
    )
    require(set(arrays) == set(values), f"Missing fields for {tag}")
    for name, shape in arrays.items():
        a = values[name]
        require(a.shape == shape and np.isfinite(a).all(), f"{tag} {name}")
    require(values["brake"].dtype == np.bool_ and np.abs(values["actions"]).max() <= 1.0, tag)
    d, r = pose_errors(cases, body, values["pose"])
    entry, hit = attainment(d, r)
    # Recount the streak using a second algorithm. Preserve a hit once it occurs.
    valid = (d <= 20.0) & (r <= np.deg2rad(20.0))
    streak = np.zeros(N, dtype=int)
    solved = np.full(N, -1, dtype=int)
    for j, inside in enumerate(valid.T):
        streak = np.where(inside, streak + 1, 0)
        solved[(solved < 0) & (streak == 10)] = j + 1
    require(np.array_equal(solved, hit), f"Hold counter for {tag}")
    require(
        outcome.pop("outcome")
        == dict(first=entry.tolist(), hold=hit.tolist(), solved=int((hit > 0).sum())),
        f"Grade for {tag}",
    )
    outcome["receipt"] = sha(record)
    views = np.stack([values["observation"][:, 0], values["goal"]], axis=1)
    return outcome, np.stack([entry, hit], 1), views


def tabulate(root, cases):
    data = {}
    eyes = {}
    logs = {}
    for condition in conditions():
        seed, method, body, view = condition
        tag = key(*condition)
        meta, events, guess = check_trace(root, tag, cases, body)
        logs[tag] = meta
        data[condition] = events
        reference = eyes.setdefault((body, view), guess)
        require(np.array_equal(reference, guess), f"Different starting observations on {tag}")
    table = io.StringIO()
    optics = io.StringIO()
    a = csv.writer(table, lineterminator="\n")
    b = csv.writer(optics, lineterminator="\n")
    a.writerow(SCORES)
    b.writerow(OBS)
    for shape, view in CELLS:
        for j, pair in enumerate(eyes[shape, view]):
            b.writerow([shape, view, j, *[format(float(x), ".9g") for x in pair.ravel()]])
        for seed in SEEDS:
            cells = [data[seed, m, shape, view] for m in METHODS]
            for j, row in enumerate(np.concatenate(cells, axis=1)):
                a.writerow([shape, view, seed, j, *row])
    return {
        "trials.csv": table.getvalue(),
        "visual.csv": optics.getvalue(),
        "receipts.json": json.dumps(logs, indent=2, allow_nan=False) + "\n",
    }


def validate_receipts(logs, time):
    keys = {key(*v) for v in conditions()}
    require(set(logs) == keys, "Incomplete run log")
    markers = {}
    random = set()
    for condition in conditions():
        tag = key(*condition)
        d = logs[tag]
        require(d["registry"] == EXPECTED and d["key"] == tag and d["replay"] is True, tag)
        require(
            time < datetime.fromisoformat(d["begin"]) <= datetime.fromisoformat(d["finish"]), tag
        )
        identity = d["identity"]
        require(set(identity) == {"start", "goal", "rng_before", "rng_after"}, tag)
        for h in [d["trajectory"], d["receipt"], *identity.values()]:
            require(DIGEST.fullmatch(h), f"Malformed digest on {tag}")
        original = markers.setdefault(condition[-2:], identity)
        require(original == identity, f"Unpaired images or random draws in {tag}")
        random.add((identity["rng_before"], identity["rng_after"]))
    require(len(random) == 1, "Random stream differs across conditions")
    require(len({d["start"] for d in markers.values()}) == len(CELLS), "Duplicate images")
    require(len({d["goal"] for d in markers.values()}) == len(CELLS), "Duplicate targets")


def decode(scores, visual):
    rows = csv.reader(io.StringIO(scores))
    require(next(rows) == SCORES, "Results header")
    data = np.empty((len(CELLS), len(SEEDS), N, len(METHODS), 2), dtype=int)
    for i, (shape, view) in enumerate(CELLS):
        for k, seed in enumerate(SEEDS):
            for j in range(N):
                row = next(rows)
                require(row[:4] == [shape, view, str(seed), str(j)], "Pairing mismatch")
                data[i, k, j] = np.asarray(row[4:], dtype=int).reshape(len(METHODS), 2)
    require(next(rows, None) is None, "Extra score rows")
    entry, hit = data[..., 0], data[..., 1]
    require(((entry == -1) | ((entry > 0) & (entry <= STEPS))).all(), "Entry time")
    require(
        ((hit == -1) | ((entry > 0) & (hit >= entry + HOLD - 1) & (hit <= STEPS))).all(),
        "Hold time",
    )
    visual = csv.reader(io.StringIO(visual))
    require(next(visual) == OBS, "Visual header")
    values = np.empty((len(CELLS), N, 2, 6), dtype=np.float32)
    for i, (body, view) in enumerate(CELLS):
        for j in range(N):
            row = next(visual)
            require(row[:3] == [body, view, str(j)], "Visual row order")
            values[i, j] = np.array(row[3:], dtype=np.float32).reshape(2, 6)
    require(next(visual, None) is None and np.isfinite(values).all(), "End of visual file")
    require(np.allclose(np.linalg.norm(values[..., 4:6], axis=-1), 1.0, atol=1e-6), "Yaw estimates")
    return entry, hit, values.astype(float)


def stat(x):
    return round(float(x), 6)


def sensing(table, view, z):
    """Compare the observed displacement to the physical one in nominal table units."""
    scale = 512 / 224
    truth = table[:, 1, 2:] - table[:, 0, 2:]
    est = (z[:, 1, 2:4] - z[:, 0, 2:4]) * scale
    turn = np.arctan2(z[:, :, 5], z[:, :, 4])
    position = np.linalg.norm(truth[:, :2] - est, axis=-1)
    angle = np.rad2deg(np.abs(wrap(turn[:, 1] - turn[:, 0] - truth[:, 2])))
    # Separate image localization from conversion between camera and table coordinates.
    projected = (CAMERAS[view].project(table[..., :2]) + 0.5) / scale - 0.5
    pusher = np.linalg.norm(projected - z[..., :2], axis=-1)
    return dict(
        median_translation_px=stat(np.median(position)),
        median_angle_deg=stat(np.median(angle)),
        median_projected_pusher_px=stat(np.median(pusher)),
        angle_over_20=int((angle > 20).sum()),
        translation_over_20=int((position > 20).sum()),
    )


def contrast(a, b):
    delta = a.astype(int) - b.astype(int)
    return dict(
        points=stat(delta.mean() * 100),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        ties=int((delta == 0).sum()),
    )


def summarize(entry, hit):
    rows = {}
    for j, method in enumerate(METHODS):
        t = hit[..., j]
        any_entry = entry[..., j] > 0
        wins = t > 0
        rows[method] = dict(
            n=t.size,
            solved=int(wins.sum()),
            rate_pct=stat(100 * wins.mean()),
            entered=int(any_entry.sum()),
            within_16=int((any_entry & (entry[..., j] <= 16)).sum()),
            within_20=int((wins & (t <= 20)).sum()),
            by_seed=wins.sum(axis=(0, 2)).tolist(),
            mean_commands_capped=stat(np.where(wins, t, STEPS).mean()),
        )
    return {
        "arms": rows,
        "versus": {
            method: contrast(hit[..., 0] > 0, hit[..., j] > 0)
            for j, method in enumerate(METHODS)
            if j
        },
    }


def interval(per_task, draws, level):
    # Keep all cameras, outlines and fits for each base task together.
    require(per_task.shape == (N,), "Resample base tasks only")
    p = (1 - level) / 2
    boots = per_task[draws].mean(1) * 100
    return [stat(x) for x in np.quantile(boots, [p, 1 - p])]


def analyze(entry, hit, z, cases):
    cells = {}
    for i, (shape, view) in enumerate(CELLS):
        out = summarize(entry[[i]], hit[[i]])
        out["visual"] = sensing(cases.astype(float), view, z[i])
        cells[f"{shape}_{view}"] = out
    groups = {k: summarize(entry[j], hit[j]) for k, j in GROUPS.items()}
    primary = groups["joint"]
    rng = np.random.Generator(np.random.PCG64(BOOT_RNG))
    draws = rng.integers(N, size=(DRAWS, N))
    for j, method in enumerate(METHODS[1:], 1):
        treatment = (hit[..., 0] > 0).astype(float) - (hit[..., j] > 0).astype(float)
        delta = treatment[GROUPS["joint"]].mean((0, 1))
        orig = treatment[GROUPS["original"]].mean((0, 1))
        score = primary["versus"][method]
        level = 0.975 if method in ("smooth", "chord") else 0.95
        score.update(
            interval_level=level,
            interval_pp=interval(delta, draws, level),
            task_wins=int((delta > 0).sum()),
            task_ties=int((delta == 0).sum()),
            task_losses=int((delta < 0).sum()),
            change_from_original_pp=stat(100 * (delta - orig).mean()),
            change_from_original_interval95=interval(delta - orig, draws, 0.95),
        )
    return dict(
        lock=EXPECTED,
        base_tasks=N,
        training_seeds=list(SEEDS),
        arms=list(METHODS),
        attempts=int(hit.size),
        panels=groups,
        cells=cells,
        resampling=dict(unit="base task", seed=BOOT_RNG, draws=DRAWS),
    )


def check(directory=BASE, root=None, export=False):
    timestamp = check_lock()
    cases = load_cases()
    if export and root is None:
        raise ValueError("Supply the trace directory with --traces")
    if root is not None:
        evidence = tabulate(root, cases)
    else:
        evidence = {
            name: (directory / name).read_text()
            for name in ("trials.csv", "visual.csv", "receipts.json")
        }
    validate_receipts(json.loads(evidence["receipts.json"]), timestamp)
    x = decode(evidence["trials.csv"], evidence["visual.csv"])
    report = analyze(*x, cases)
    evidence["summary.json"] = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if export:
        directory.mkdir(exist_ok=True, parents=True)
        require(
            not any((directory / n).exists() for n in evidence), "Export requires fresh filenames"
        )
        for name, raw in evidence.items():
            with (directory / name).open("x") as f:
                f.write(raw)
    else:
        for name, raw in evidence.items():
            require(
                (directory / name).read_text() == raw, f"{name} differs from the reconstruction"
            )
    print("Verified", report["attempts"], "attempts on", N, "distinct starts")
    for group, row in report["panels"].items():
        print(
            group, {m: a["solved"] for m, a in row["arms"].items()}, "of", row["arms"]["fiber"]["n"]
        )
    for arm, d in report["panels"]["joint"]["versus"].items():
        print(f"Fiber minus {arm} (points)", d["points"], d["interval_pp"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, help="Regrade poses from results/transfer")
    parser.add_argument(
        "--out", type=Path, help="Write fresh tables and JSON to an empty directory"
    )
    args = parser.parse_args()
    check(args.out or BASE, args.traces, args.out is not None)
