"""Registered comparisons for contact-frame prediction under the 25-command cap."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, GROUPS, generate, validate
from experiments.replication.design import LOCK as PARENT
from experiments.replication.design import load as previous
from experiments.transfer.design import SEEDS, STEPS, Body, Camera
from experiments.transfer.records import HEADER, load_cases, read, require, sha, write

DRAW = 135019684
DEV = ((45038793, 16), (572923, 28), (33460029, 24))
DRAWS = 50000
BOOTSTRAP = 81423706
PARENT_SHA = "fecc65f9a74732dc6f9a59f631f6f24b0616099e7d0211d1f34dc30392389095"
ROOT = Path("benchmarks/contour")
TRACES = Path("results/contour")
DESIGN = ROOT / "settings.json"
TABLE = ROOT / "cases.csv"
LOCK = ROOT / "lock.json"
PLAY = {"fixed": "fixed", "unmatched": "varied", "contour": "varied", "radial": ""}
SOURCES = [
    *(
        Path("fiber/contour") / f"{f}.py"
        for f in ("__init__", "board", "controller", "model", "outline", "pose", "search")
    ),
    *(
        Path("experiments/contour") / f"{f}.py"
        for f in ("__init__", "design", "play", "train", "run", "statistics", "preflight")
    ),
    Path("requirements/contour.txt"),
    Path("requirements/pro.txt"),
    ROOT / "protocol.md",
    DESIGN,
    TABLE,
]
# Value = checkpoint family, proposal generator, deadline-aware search.
ARMS = {
    "legacy": ("pro", "fiber", False),
    "contour": ("contour", "fiber", True),
    "frame": ("radial", "fiber", True),
    "static": ("contour", "static", True),
    "geometry": ("pro", "fiber", False),
    "pace": ("pro", "fiber", True),
    "fixed": ("fixed", "fiber", True),
    "slow": ("contour", "fiber", False),
    "unmatched": ("unmatched", "fiber", True),
    "chord": ("contour", "chord", True),
    "smooth": ("contour", "smooth", True),
}
PANELS = {"fresh": tuple(ARMS), "prior": ("legacy", "contour", "frame", "static")}
TESTS = (
    ("contour", "legacy"),
    ("frame", "legacy"),
    ("geometry", "legacy"),
    ("pace", "geometry"),
    ("frame", "pace"),
    ("contour", "frame"),
    ("contour", "fixed"),
    ("contour", "slow"),
    ("contour", "unmatched"),
    ("contour", "static"),
    ("contour", "chord"),
    ("contour", "smooth"),
)


def key(panel, j, arm, seed):
    return f"{panel}_pair{j:02d}_{arm}_s{seed}"


def weights(family, seed):
    return Path("models") / f"{family}_{seed}.pt"


def separate(settings, tasks):
    """Reject a sample with a reused shape, view, search seed, start or goal."""
    validate(settings, tasks)
    history = [previous(), *(generate(seed, n) for seed, n in DEV)]
    old = [s for ss, _ in history for s in ss]
    for label, factory in (("body", Body), ("camera", Camera)):
        past = {factory(**s[label]) for s in old}
        present = {factory(**s[label]) for s in settings}
        require(present.isdisjoint(past), f"Reused {label}")
    require(not {s["rng"] for s in settings}.intersection(s["rng"] for s in old), "Seed reuse")
    rows = [load_cases(), *(x for _, x in history)]
    seen = {r.tobytes() for table in rows for r in table.reshape(-1, 5)}
    current = {r.tobytes() for r in tasks.reshape(-1, 5)}
    require(len(current) == 2 * GROUPS * COUNT and current.isdisjoint(seen), "Repeated pose")


def export():
    s, t = generate(DRAW)
    separate(s, t)
    ROOT.mkdir(exist_ok=True, parents=True)
    write(DESIGN, s)
    with TABLE.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair", *HEADER.split(",")])
        for i, group in enumerate(t):
            for j, row in enumerate(group):
                w.writerow([i, j, *[format(float(x), ".9g") for x in row.ravel()]])


def load(panel="fresh"):
    if panel == "prior":
        return previous()
    require(panel == "fresh", "Unknown panel")
    settings = read(DESIGN)
    rows = np.loadtxt(TABLE, dtype="<f4", delimiter=",", skiprows=1)
    ids = list(itertools.product(range(GROUPS), range(COUNT)))
    require(np.array_equal(rows[:, :2], ids), "Task order")
    tasks = rows[:, 2:].reshape(GROUPS, COUNT, 2, 5)
    expected, original = generate(DRAW)
    require(expected == settings and np.array_equal(tasks, original), "Unexpected sample")
    separate(settings, tasks)
    return settings, tasks


def index():
    require(sha(PARENT) == PARENT_SHA, "Parent changed")
    require(
        sha("fiber/contour/board.py") == sha("experiments/replication/rectify.py"),
        "Different rectification",
    )
    return dict(
        parent=PARENT_SHA,
        draw=DRAW,
        development=[list(d) for d in DEV],
        fits=list(SEEDS),
        steps=STEPS,
        tasks_per_panel=GROUPS * COUNT,
        panels={p: list(a) for p, a in PANELS.items()},
        attempts={p: GROUPS * COUNT * len(SEEDS) * len(a) for p, a in PANELS.items()},
        arms={a: list(v) for a, v in ARMS.items()},
        resamples=DRAWS,
        bootstrap=BOOTSTRAP,
        contrasts=[list(t) for t in TESTS],
        files={str(p): sha(p) for p in SOURCES},
    )


if __name__ == "__main__":
    export()
    load()
    print("Generated and checked all fresh cases")
