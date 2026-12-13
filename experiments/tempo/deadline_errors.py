"""Dissect the 16 decisions before a 25-command hold becomes unreachable.

All information here is post hoc. Pose errors are measured in the simulator.
The first significant visual movement is a proxy, not the start of contact.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, errors
from experiments.transfer.design import ANGLE, POSITION
from experiments.transfer.records import read, require, sha

from .development import BASE, inputs, load, pilot
from .extra_report import ART, OUT, check
from .travel import DRAWS, distances

FOLDER = OUT / "deadline"
HEADER = (
    "draw",
    "pair",
    "start",
    "entry",
    "hold",
    "travel",
    "best_ratio",
    "best_step",
    "center16",
    "radians16",
    "movement",
    "pre_move_slack",
    "min_peak",
    "turn_rad",
)
N = 16


def measures(cases, body, d):
    pos, angle = errors(cases, body, d["pose"])
    ratio = np.maximum(pos[:, :N] / POSITION, angle[:, :N] / ANGLE)
    views = d["observation"].astype(float)
    motion = np.linalg.norm(np.diff(views[:, :, 2:4], axis=1), axis=-1)
    heading = np.linalg.norm(np.diff(views[:, :, 4:6], axis=1), axis=-1)
    event = (motion > 0.95) | (heading > 0.048)
    first = np.where(event.any(1), event.argmax(1) + 1, -1)
    commands = d["actions"][:, :N].astype(float)
    earlier = (np.arange(1, N + 1) < first[:, None]) | (first[:, None] < 0)
    unused = earlier.sum(1) - abs((commands * earlier[..., None]).sum(1)).max(1)
    peak = abs(commands).max(-1).min(1)
    a = cases[:, 0, 4].astype(float) - cases[:, 1, 4].astype(float)
    turn = abs(np.arctan2(np.sin(a), np.cos(a)))
    return (
        distances(cases)[:, 2],
        ratio.min(1),
        ratio.argmin(1) + 1,
        pos[:, N - 1],
        angle[:, N - 1],
        first,
        unused,
        peak,
        turn,
    )


def ledger(root):
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(HEADER)
    indices = {k: read(ART / (k + ".json"))["files"] for k in ("tempo-development", "tempo-impact")}
    for draw in DRAWS:
        for j, (body, cases) in enumerate(inputs(draw)):

            def get(name, folder, tag):
                file = Path(folder) / pilot(draw, tag) / f"trial{j:02d}.npz"
                require(
                    sha(root / file) == indices[name]["results/" + str(file)]["sha256"], "Digest"
                )
                return load(root / file)

            ref = get("tempo-development", "tempo-dev", BASE)
            d = get("tempo-impact", "tempo-impact", "tempo")
            first, hold = check(ref, cases, body, 25, ref)
            check(d, cases, body, 40, ref)
            for key in ("observation", "actions", "pose", "pusher", "velocity", "brake"):
                require(np.array_equal(ref[key], d[key][:, :25]), "Different prefixes")
            terms = measures(cases, body, d)
            for i in range(COUNT):
                w.writerow([draw, j, i, first[i], hold[i], *[v[i].item() for v in terms]])
    return stream.getvalue()


def statistics(text):
    rows = csv.reader(io.StringIO(text))
    require(tuple(next(rows)) == HEADER, "Fields")
    data = np.asarray(list(rows), float)
    require(data.shape == (2080, len(HEADER)) and np.isfinite(data).all(), "Input")
    keys = np.array(
        [
            [draw, j, i]
            for draw, n in zip(DRAWS, (28, 24), strict=True)
            for j in range(n)
            for i in range(COUNT)
        ]
    )
    require(np.array_equal(keys, data[:, :3]), "Ordering")
    entry, hold, travel, gap, step, pos, angle, move, slack, peak, turn = data[:, 3:].T
    ok = hold > 0
    require(((hold == -1) | ((entry > 0) & (entry + 9 <= hold) & (hold <= 25))).all(), "Bad hold")
    require(np.array_equal((entry > 0) & (entry <= 16), gap <= 1.0), "Deadline")
    require(((step >= 1) & (step <= 16) & (peak <= 1) & (peak >= 0) & (slack >= 0)).all(), "Bounds")

    def record(m):
        def count(mask):
            return int((mask & m).sum())

        def median(x):
            return float(np.median(x[m]))

        return dict(
            n=int(m.sum()),
            on_time=count((entry > 0) & (entry <= 16)),
            never=count(entry < 0),
            nearest_at_16=count(step == 16),
            within_110pct=count(gap <= 1.1),
            at_least_twice=count(gap >= 2),
            position_only=count((pos > POSITION) & (angle <= ANGLE)),
            angle_only=count((pos <= POSITION) & (angle > ANGLE)),
            outside_both=count((pos > POSITION) & (angle > ANGLE)),
            saturated=count(peak == 1),
            within_one_millionth=count(peak >= 1 - 1e-6),
            approach_near_limit=count(slack < 1e-4),
            at_least_one_unused=count(slack >= 1),
            above_600=count(travel >= 600),
            first_motion_missing=count(move < 0),
            medians=dict(
                travel=median(travel),
                first_motion=median(move),
                center=median(pos),
                degrees=median(np.degrees(angle)),
                best_ratio=median(gap),
                best_move=median(step),
                min_peak=median(peak),
                slack=median(slack),
                goal_turn_degrees=median(np.degrees(turn)),
            ),
        )

    return dict(
        miss=record(~ok),
        miss_below_600=record(~ok & (travel < 600)),
        miss_at_least_600=record(~ok & (travel >= 600)),
        last_tick=record(hold == 25),
        earlier=record(ok & (hold < 25)),
    )


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--root", type=Path)
    c.add_argument("--write", action="store_true")
    args = c.parse_args()
    table = FOLDER / "cases.csv"
    output = FOLDER / "summary.json"
    text = ledger(args.root) if args.root else table.read_text()
    results = statistics(text)
    summary = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.write:
        require(args.root, "Generate from traces")
        FOLDER.mkdir(exist_ok=True, parents=True)
        table.write_text(text)
        output.write_text(summary)
    require(text == table.read_text() and summary == output.read_text(), "Changed measurements")
    print(results["miss"])
