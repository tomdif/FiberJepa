"""Replay validation failures after scoring. No model runs in this process.

Only the evaluator reads simulator coordinates. The files contain distance
traces and simple diagnostics, not observations or training labels for models.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from fiber.vision import push_frame

from .transcript import ROOT, check, check_trial, emit, read


def magnitude(v):
    return float(np.linalg.norm(v))


def wrapped(angle):
    return np.abs(np.arctan2(np.sin(angle), np.cos(angle)))


def gaps(goal, actual):
    tip = magnitude(goal[:2] - actual[:2])
    block = magnitude(goal[2:4] - actual[2:4])
    angle = np.degrees(wrapped(goal[4] - actual[4]))
    pos = np.hypot(tip, block)
    return [float(x) for x in (tip, block, angle, pos, max(pos, angle) / 20)]


def push(db, sim, row):
    ids = row["row"] + np.array([0, 25])
    start, goal = [db._f["state"][int(k)].astype(np.float64) for k in ids]
    seen = [bool(np.isfinite(push_frame(frame, edge=True)[:2]).all()) for frame in db.frames(ids)]
    start_gap = gaps(goal, start)
    contacts, data = 0, []
    for u in row["actions"]:
        ob, _, hit, truncated, _ = sim.step(np.array(u, np.float64))
        check(not hit and not truncated, "Unexpected success")
        contacts += int(sim.n_contact_points > 0)
        g = gaps(goal, ob["state"])
        check(g[-1] >= 1.0, "Hit in replay")
        data.append(g)
    a = np.asarray(data)
    best = int(a[:, -1].argmin())
    return dict(
        visible=seen,
        initial=start_gap,
        contacts=contacts,
        best=best + 1,
        angle_ok=int((a[:, 2] < 20).sum()),
        tip_ok=int((a[:, 0] < 20).sum()),
        block_ok=int(((a[:, 1] < 20) & (a[:, 2] < 20)).sum()),
        pose_alone=int(((a[:, 1] < 20) & (a[:, 2] < 20) & (a[:, 0] >= 20)).sum()),
        combined_position_ok=int((a[:, 3] < 20).sum()),
        tail_distance=magnitude(np.array(row["actions"][-10:]).sum(axis=0)),
        trace=data,
    )


def reach(db, sim, row):
    goal = db._f["qpos"][row["row"] + 25]
    a = []
    for u in row["actions"]:
        _, _, hit, truncated, _ = sim.step(np.array(u, np.float64))
        check(not hit and not truncated, "Unexpected success")
        err = sim.env.physics.data.qpos - goal
        a.append([*np.abs(err).tolist(), *wrapped(err).tolist()])
    err = np.asarray(a)
    tol = float(sim.env.task.qpos_threshold)
    return dict(
        tolerance=tol,
        best=float(err[:, :2].max(1).min()),
        wrapped_best=float(err[:, 2:].max(1).min()),
        trace=a,
    )


def run(folder, output, history):
    report = {}
    for task, callback in (("pusht", push), ("reacher", reach)):
        raw = read(folder / history / (task + ".json"))
        check(not raw["config"]["smoke"] and raw["config"]["init"] == 867254, "Validation only")
        with closing(Archive(task)) as db:
            sim = make_env(task)
            rows = []
            try:
                for i, item in enumerate(raw["records"]):
                    check_trial(item, task)
                    if item["first_hit"]:
                        continue
                    r = item["row"]
                    check(db.episodes.ep[r] in set(db.episodes.val), "Validation only")
                    db.configure(sim, r, 25, raw["config"]["seed"] + i)
                    details = callback(db, sim, item)
                    data = dict(
                        index=i, row=r, episode=item["episode"], start=item["start"], **details
                    )
                    rows.append(data)
                    if task == "pusht":
                        best = data["trace"][data["best"] - 1]
                        print(
                            i,
                            data["visible"],
                            data["contacts"],
                            data["best"],
                            [round(x, 1) for x in best],
                            data["tip_ok"],
                            data["block_ok"],
                            data["combined_position_ok"],
                            round(data["tail_distance"], 3),
                            flush=True,
                        )
                    else:
                        print(
                            i,
                            "arm",
                            data["tolerance"],
                            data["best"],
                            data["wrapped_best"],
                            flush=True,
                        )
            finally:
                close_env(sim)
            report[task] = rows
    emit(output, dict(method=folder.name, history=history, misses=report), True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=ROOT / "development/bare")
    cli.add_argument("--history", choices=("cold", "past"), default="cold")
    cli.add_argument("--output", type=Path, required=True)
    run(**vars(cli.parse_args()))
