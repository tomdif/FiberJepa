"""Sampling, paired contrasts and immutable evidence for the Tempo study."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np

from experiments.contour.design import DEV
from experiments.contour.design import LOCK as PARENT
from experiments.contour.design import load as contour
from experiments.replication.design import COUNT, generate, validate
from experiments.replication.design import load as previous
from experiments.transfer.design import HOLD, SEEDS, STEPS, Body, Camera
from experiments.transfer.records import HEADER, load_cases, read, require, sha, write

PARENT_SHA = "766689c7e7aa9087ead77a68322127050ba343e0ac4acc80b2b6209247b66f72"
GROUPS = 240
FIRST_DRAW = 91634027
BOOTSTRAP = 45143761
DRAWS = 100000
ROOT = Path("benchmarks/tempo")
TABLE = ROOT / "cases.csv"
DESIGN = ROOT / "settings.json"
LOCK = ROOT / "lock.json"
TRACES = Path("results/tempo")
END = STEPS - HOLD + 1
CAPS = (25, 26, 27, 28, 29, 30, 32, 35, 40, 45, 50, 60, 75, 100)
# Rows are (intermediate routes, remaining-time estimate, inverse flow).
FACTORS = {
    "direct": (0, 0, 0),
    "routes": (1, 0, 0),
    "clock": (0, 1, 0),
    "inverse": (0, 0, 1),
    "routes_clock": (1, 1, 0),
    "routes_inverse": (1, 0, 1),
    "clock_inverse": (0, 1, 1),
    "tempo": (1, 1, 1),
}
OPTIONS = {
    name: dict(waypoints=bool(a), branch=bool(a), use_clock=bool(b), use_flow=bool(c))
    for name, (a, b, c) in FACTORS.items()
}
OPTIONS.update(
    {
        "waypoints": dict(branch=False),
        "branch": dict(waypoints=False),
        "geometric_suffix": dict(learned_branch=False),
        "static": dict(method="static"),
        "chord": dict(method="chord"),
        "smooth": dict(method="smooth"),
        "contour_weights": dict(predictor="contour"),
        "saturated": dict(predictor="saturated"),
        "refit": dict(predictor="refit"),
        "pose_only": dict(predictor="poseonly"),
    }
)
ARMS = ("legacy", "contour", *OPTIONS)
# The extra time arms remain separate from the strict experiment. Two
# replay the entire strict policy prefix and two share only the first 16.
EXTRA = {
    "contour_resume": ("contour", STEPS, False),
    "tempo_resume": ("tempo", STEPS, False),
    "renew": ("tempo", END, False),
    "recovery": ("tempo", END, True),
}
CONTRASTS = (
    ("tempo", "legacy"),
    ("tempo", "contour"),
    ("tempo", "direct"),
    ("tempo", "clock_inverse"),
    ("tempo", "routes_inverse"),
    ("tempo", "routes_clock"),
    ("tempo", "waypoints"),
    ("tempo", "branch"),
    ("tempo", "geometric_suffix"),
    ("tempo", "static"),
    ("tempo", "chord"),
    ("tempo", "smooth"),
    ("tempo", "pose_only"),
    ("tempo", "refit"),
    ("refit", "pose_only"),
    ("refit", "saturated"),
    ("saturated", "contour_weights"),
    ("contour_weights", "contour"),
)
MARGINAL = ("routes", "clock", "inverse")
SOURCES = [
    *(
        Path("fiber/tempo") / f"{v}.py"
        for v in (
            "__init__",
            "controller",
            "search",
            "routes",
            "scoring",
            "features",
            "model",
            "edge",
            "ratchet",
            "recovery",
            "timing",
        )
    ),
    *(
        Path("experiments/tempo") / f"{v}.py"
        for v in (
            "__init__",
            "design",
            "play",
            "search",
            "practice",
            "planner",
            "project",
            "guided",
            "learn",
            "curriculum",
            "adapt",
            "run",
            "statistics",
            "preflight",
            "registry",
        )
    ),
    DESIGN,
    TABLE,
    ROOT / "protocol.md",
]


def label(j, arm, seed):
    return f"pair{j:03d}_{arm}_s{seed}"


def history():
    sets = [previous(), contour(), *(generate(d, n) for d, n in DEV)]
    known = [item for ss, _ in sets for item in ss]
    used = [load_cases(), *(t for _, t in sets)]
    return known, {r.tobytes() for group in used for r in group.reshape(-1, 5)}


def clean(spec, values, known, poses):
    for k, cls in (("body", Body), ("camera", Camera)):
        if not {cls(**s[k]) for s in spec}.isdisjoint(cls(**s[k]) for s in known):
            return False
    if not {s["rng"] for s in spec}.isdisjoint(s["rng"] for s in known):
        return False
    rows = {r.tobytes() for r in values.reshape(-1, 5)}
    return len(rows) == 2 * GROUPS * COUNT and rows.isdisjoint(poses)


def draw():
    known, poses = history()
    for seed in itertools.count(FIRST_DRAW):
        spec, cases = generate(seed, GROUPS)
        if clean(spec, cases, known, poses):
            validate(spec, cases, GROUPS)
            return seed, spec, cases


def export():
    require(not LOCK.exists() and not TRACES.exists(), "This study is already locked or running")
    ROOT.mkdir(parents=True, exist_ok=True)
    seed, settings, table = draw()
    write(DESIGN, dict(draw=seed, pairs=settings))
    with TABLE.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["pair", *HEADER.split(",")])
        for i, group in enumerate(table):
            for k, row in enumerate(group):
                w.writerow([i, k, *[format(float(a), ".9g") for a in row.ravel()]])
    print(seed, len(settings), len(table) * COUNT)


def load():
    settings = read(DESIGN)
    rows = np.loadtxt(TABLE, dtype="<f4", delimiter=",", skiprows=1)
    require(
        np.array_equal(rows[:, :2], list(itertools.product(range(GROUPS), range(COUNT)))),
        "Task order",
    )
    cases = rows[:, 2:].reshape(GROUPS, COUNT, 2, 5)
    d, s, x = draw()
    require(settings == dict(draw=d, pairs=s) and np.array_equal(x, cases), "Unexpected panel")
    return s, cases


def index():
    require(sha(PARENT) == PARENT_SHA, "Changed parent")
    return dict(
        parent=PARENT_SHA,
        first_draw=FIRST_DRAW,
        draw=read(DESIGN)["draw"],
        groups=GROUPS,
        count=COUNT,
        fits=list(SEEDS),
        steps=STEPS,
        hold=HOLD,
        arms=list(ARMS),
        options=OPTIONS,
        factors={k: list(v) for k, v in FACTORS.items()},
        extra={k: list(v) for k, v in EXTRA.items()},
        caps=list(CAPS),
        comparisons=[list(c) for c in CONTRASTS],
        main_effects=list(MARGINAL),
        draws=DRAWS,
        bootstrap=BOOTSTRAP,
        development=[list(v) for v in DEV],
        strict_attempts=GROUPS * COUNT * len(SEEDS) * len(ARMS),
        extended_attempts=GROUPS * COUNT * len(SEEDS) * len(EXTRA),
        files={str(f): sha(f) for f in SOURCES},
    )


if __name__ == "__main__":
    export()
    load()
