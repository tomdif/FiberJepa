"""Recreate the stance lookup from a grid of simulated kinematic queries.

No room, demonstrations or simulator are loaded. The release includes the
geometry identified from training, so this check also works on CPU.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .motion import waypoints
from .perception import Radio
from .response import forward
from .stance import reach

MODEL = json.loads(Path("benchmarks/behavior/response.json").read_text())
BEARINGS = range(-180, 181, 15)
RADII = tuple(i / 1000 for i in range(650, 951, 25))


def check_pose(azimuth, distance, yaw=0.0, flex=False):
    theta = np.deg2rad(azimuth)
    normal = np.array([np.cos(theta + yaw), np.sin(theta + yaw)])
    center = distance * np.array([np.cos(yaw), np.sin(yaw)])
    radio = Radio(center, normal, None, 0, None)
    side = 1 if (yaw if yaw else normal[1]) >= 0 else -1
    geom = MODEL["left" if side == 1 else "right"]
    _, _, before, end = waypoints(geom, radio, side, -0.0075, flex=flex)
    n = np.r_[normal, 0]

    def evaluate(q, offset):
        p, r = forward(q, geom)
        tip = p + 0.018 * r[:, 2]
        goal = radio.button - 0.0075 * n + offset
        return np.linalg.norm(tip - goal), -r[:, 2] @ n

    e, f = evaluate(end, 0)
    b, a = evaluate(before, 0.065 * n + np.r_[0.0, 0.0, 0.019])
    return [azimuth, distance, e, f, b, a]


def radius(measurements):
    _, d, e, f, b, a = measurements.T
    ok = (e < 0.009) & (f > 0.1) & (b < 0.035) & (a > -0.15)
    return d[ok].max(initial=0.62)


def grid(workers):
    with mp.get_context("spawn").Pool(workers) as pool:
        records = np.array(pool.starmap(check_pose, [(t, d) for t in BEARINGS for d in RADII]))
    print("bearing_deg   largest_feasible_m   controller_m")
    for t in BEARINGS:
        limit = radius(records[records[:, 0] == t])
        phi = np.deg2rad(t)
        used = reach(np.cos(phi), np.sin(phi))
        print(f"{t:11d} {limit:20.3f} {used:14.3f}")
        # The hand-entered table uses one grid cell less at +60 degrees,
        # where the final position error is just under 9 mm.
        np.testing.assert_allclose(used, limit - (0.025 if t == 60 else 0), atol=1e-9)
    return records


def relaxed(workers):
    jobs = [(t, j / 1000, 0.0, True) for t in BEARINGS for j in range(700, 1276, 25)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = np.array(pool.starmap(check_pose, jobs))
    for t in BEARINGS:
        print(t, radius(rows[rows[:, 0] == t]))
    return rows


def tilted(workers):
    jobs = [
        (t, j / 1000, yaw) for t in BEARINGS for j in range(650, 1051, 25) for yaw in (-0.50, 0.50)
    ]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = np.array(pool.starmap(check_pose, jobs)).reshape(len(BEARINGS), -1, 2, 6)
    for t, group in zip(BEARINGS, rows, strict=True):
        print(t, radius(group[:, 0]), radius(group[:, 1]))
    from .stance import angled_reach

    for t, group in zip(BEARINGS, rows, strict=True):
        phi = np.deg2rad(t)
        extent, yaw = angled_reach(np.cos(phi), np.sin(phi))
        expected = radius(group[:, int(yaw > 0)])
        np.testing.assert_allclose(extent, expected, atol=1e-9)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--csv", type=Path)
    p.add_argument("--tilted", action="store_true")
    p.add_argument("--relaxed", action="store_true")
    args = p.parse_args()
    if args.tilted:
        data = tilted(args.workers)
        if args.csv is not None:
            with args.csv.open("x") as out:
                xyz = np.column_stack(
                    [data.reshape(-1, 6), np.tile([-0.50, 0.50], data.size // 12)]
                )
                np.savetxt(
                    out,
                    xyz,
                    delimiter=",",
                    fmt=["%d", "%.3f", *["%.8f"] * 4, "%.2f"],
                    header="bearing_deg,distance_m,end_error_m,end_cosine,approach_error_m,approach_cosine,yaw_rad",
                    comments="",
                )
        raise SystemExit(0)
    rows = relaxed(args.workers) if args.relaxed else grid(args.workers)
    if args.csv is not None:
        with args.csv.open("x") as out:
            np.savetxt(
                out,
                rows,
                delimiter=",",
                fmt=["%d", "%.3f", *["%.8f"] * 4],
                header="bearing_deg,distance_m,end_error_m,end_cosine,approach_error_m,approach_cosine",
                comments="",
            )
