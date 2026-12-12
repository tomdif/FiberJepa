"""A second, independent sample of paired physical outlines, views and tasks."""

from __future__ import annotations

import csv
import itertools
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.transfer.design import (
    ANGLE,
    BODIES,
    CAMERAS,
    CHUNK,
    METHODS,
    POSITION,
    SEEDS,
    STEPS,
    Body,
    Camera,
    wrap,
)
from experiments.transfer.records import HEADER, load_cases, read, require, sha
from experiments.transfer.records import LOCK as PARENT

GROUPS = 60
COUNT = CHUNK
DRAW = 92360174
DEV = 45038793
BOOTSTRAP = 17140723
DRAWS = 50000
MODES = ("raw", "rectified")
TESTS = [(mode, "fiber", mode, m) for mode in MODES for m in METHODS[1:]] + [
    ("rectified", "fiber", "raw", "fiber")
]
ROOT = Path("benchmarks/replication")
TRACES = Path("results/replication")
TABLE = ROOT / "cases.csv"
DESIGN = ROOT / "settings.json"
LOCK = ROOT / "lock.json"
SOURCES = [
    Path("experiments/replication") / f"{f}.py"
    for f in ("__init__", "design", "rectify", "run", "preflight", "statistics")
]
CORNERS = np.array([[0.0, 0.0], [511.0, 0.0], [511.0, 511.0], [0.0, 511.0]])
PARENT_SHA = "4e5a820b28ee1f48c3349ed1718e3bffbbd2357f365833cf6eb4df58b3a47ec9"


def dimensions():
    for w, h, v in itertools.product(range(80, 133, 2), range(24, 49), range(24, 69, 2)):
        d, rem = divmod(6300 - w * h, v)
        if rem == 0 and 40 <= d <= 108:
            yield (w, h, v, d)


def pose(rng, body):
    while True:
        p = rng.uniform([8, 8, 0], [503, 503, np.pi * 2])
        if body.valid_pose(p):
            break
    while True:
        u = rng.uniform(22, 489, size=2)
        if body.valid_pusher(u, p):
            return np.concatenate([u, p])


def tasks(rng, body):
    rows = []
    while len(rows) < COUNT:
        a, b = pose(rng, body), pose(rng, body)
        d = b[2:] - a[2:]
        if np.linalg.norm(d[:2]) >= 2 * POSITION or abs(wrap(d[2])) >= 2 * ANGLE:
            rows.append((a, b))
    return np.asarray(rows, dtype="<f4")


def generate(seed=DRAW, n=GROUPS):
    rng = np.random.Generator(np.random.PCG64(seed))
    dims = list(dimensions())
    seen_b = set(BODIES.values())
    seen_c = set(CAMERAS.values())
    settings = []
    tables = []
    for j in range(n):
        while True:
            w, h, v, d = dims[rng.integers(len(dims))]
            q = (w + v) // 2 - 14
            body = Body(w, h, v, d, int(rng.integers(-q, q + 1)))
            if body not in seen_b:
                seen_b.add(body)
                break
        while True:
            roll = int(rng.integers(5, 31)) * int(rng.choice([-1, 1]))
            tilt = int(rng.integers(8, 31)) * int(rng.choice([-1, 1]))
            cam = Camera(
                roll,
                int(rng.integers(180)),
                tilt,
                int(rng.integers(1250, 2201)),
                int(rng.integers(630, 901)) / 1000,
                int(rng.integers(-12, 13)),
                int(rng.integers(-12, 13)),
            )
            projected = cam.project(CORNERS)
            if cam not in seen_c and projected.min() >= 10 and projected.max() <= 501:
                seen_c.add(cam)
                break
        setting = dict(
            pair=j, body=asdict(body), camera=asdict(cam), rng=int(rng.integers(1, 2**31))
        )
        settings.append(setting)
        tables.append(tasks(rng, body))
    return settings, np.stack(tables)


def validate(settings, table, n=GROUPS):
    require(len(settings) == n and table.shape == (n, COUNT, 2, 5), "Pair count")
    require(
        np.isfinite(table).all() and np.min(table[..., :2]) >= 22 and np.max(table[..., :2]) <= 489,
        "Bounds",
    )
    require(len({s["rng"] for s in settings}) == n, "Search seeds")
    historical = load_cases()
    starts = np.concatenate([historical.reshape(-1, 10), table.reshape(-1, 10)])
    require(len(starts) == len(np.unique(starts, axis=0)), "Repeated task")
    bodies = set(BODIES.values())
    cams = set(CAMERAS.values())
    for j, (s, t) in enumerate(zip(settings, table.astype(float), strict=True)):
        body, cam = Body(**s["body"]), Camera(**s["camera"])
        require(s["pair"] == j and body not in bodies and cam not in cams, "Repeated setting")
        cams.add(cam)
        bodies.add(body)
        require(body.area.sum() == 6300 and body.inertia > 0, "Mass")
        require((body.width + body.lower_width) // 2 - abs(body.offset) >= 14, "Contact edge")
        q = cam.project(CORNERS)
        require(q.min() >= 10 and q.max() <= 501, "Margin")
        require(
            body.valid_pose(t[..., 2:]).all() and body.valid_pusher(t[..., :2], t[..., 2:]).all(),
            "Clearance",
        )
        diff = t[:, 1, 2:] - t[:, 0, 2:]
        require(
            (
                (np.linalg.norm(diff[:, :2], axis=1) >= 2 * POSITION)
                | (np.abs(wrap(diff[:, 2])) >= 2 * ANGLE)
            ).all(),
            "Trivial task",
        )


def export():
    settings, pairs = generate()
    validate(settings, pairs)
    with DESIGN.open("x") as f:
        f.write(json.dumps(settings, indent=2, allow_nan=False) + "\n")
    with TABLE.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair", *HEADER.split(",")])
        for i, group in enumerate(pairs):
            for j, row in enumerate(group):
                w.writerow([i, j, *[format(float(x), ".9g") for x in row.ravel()]])


def load():
    s = read(DESIGN)
    r = np.loadtxt(TABLE, dtype=np.float32, delimiter=",", skiprows=1)
    require(
        np.array_equal(r[:, :2], np.array(list(itertools.product(range(GROUPS), range(COUNT))))),
        "Pairing",
    )
    t = r[:, 2:].reshape(GROUPS, COUNT, 2, 5)
    validate(s, t)
    return s, t


def index():
    require(sha(PARENT) == PARENT_SHA, "Parent study changed")
    return dict(
        parent=PARENT_SHA,
        tasks=GROUPS * COUNT,
        attempts=GROUPS * COUNT * len(MODES) * len(SEEDS) * len(METHODS),
        steps=STEPS,
        fits=list(SEEDS),
        draw=DRAW,
        resamples=DRAWS,
        bootstrap=BOOTSTRAP,
        contrasts=[list(item) for item in TESTS],
        files={str(p): sha(p) for p in [*SOURCES, ROOT / "protocol.md", DESIGN, TABLE]},
    )


def cell(j, mode, arm, seed):
    return f"pair{j:02d}_{mode}_{arm}_s{seed}"


def errors(cases, body, pose):
    from experiments.transfer.design import planar

    target = cases[:, None, 1, 2:].astype(float)
    theta = pose[..., 2].astype(float)
    com = pose[..., :2] + planar(body.com, theta)
    return np.linalg.norm(com - target[..., :2], axis=-1), np.abs(wrap(theta - target[..., 2]))
