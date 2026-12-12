"""Compare replanning on the original A100 with the repeated RTX run.

This exploratory audit concerns only the repeated Legacy condition. With
--physics, the original commands are also executed without replanning.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.replication.design import GROUPS, cell, errors, load
from experiments.replication.design import TRACES as BEFORE
from experiments.transfer.design import SEEDS, STEPS, Body, attainment, wrap
from experiments.transfer.records import read, require, sha

from .design import ROOT, TRACES, key

REPORT = ROOT / "devices.json"


def restore(path):
    rec = read(path / "receipt.json")
    f = path / "trajectory.npz"
    require(rec["trajectory"] == sha(f) and rec["key"] == path.name and rec["replay"], path)
    with np.load(f, allow_pickle=False) as z:
        return rec, dict(z)


def compare(physics=False):
    if physics:
        import torch

        from experiments.transfer.scene import Simulator

        torch.set_num_threads(2)
        settings, tasks = load()
        replays = []
    counts = Counter()
    first = {}
    which = {}
    paired = np.zeros((2, 2), dtype=np.int64)
    for j in range(GROUPS):
        if physics:
            sim = Simulator(Body(**settings[j]["body"]), len(tasks[j]), "cuda")
        for seed in SEEDS:
            a, x = restore(BEFORE / cell(j, "rectified", "fiber", seed))
            b, y = restore(TRACES / key("prior", j, "legacy", seed))
            if physics:
                pos, vel, pose = sim.scene(tasks[j][:, 0])
                track = []
                for u in torch.as_tensor(x["actions"], device="cuda").unbind(1):
                    pos, vel, pose = sim.step(pos, vel, pose, u)
                    track.append(torch.cat([pos, vel, pose], -1))
                observed = torch.stack(track, 1).cpu().numpy()
                old = np.concatenate([x[f] for f in ("pusher", "velocity", "pose")], -1)
                require(np.isfinite(observed).all(), "Invalid state")
                oldpos, newpos = old[..., -3:].astype(float), observed[..., -3:].astype(float)
                exact = (observed == old).all((1, 2))
                offset = np.linalg.norm(newpos[..., :2] - oldpos[..., :2], axis=-1)
                yaw = np.degrees(np.abs(wrap(newpos[..., 2] - oldpos[..., 2])))
                _, original = attainment(*errors(tasks[j], sim.body, x["pose"]))
                _, new = attainment(*errors(tasks[j], sim.body, observed[..., -3:]))
                require(original.tolist() == a["outcome"]["hold"], "Incorrect historical grade")
                replays.append(np.column_stack([exact, offset.max(1), yaw.max(1), original, new]))
            for label, r in (("original", a), ("rerun", b)):
                require(which.setdefault(label, r["runtime"]) == r["runtime"], label)
            counts["batches"] += 1
            for scope in ("raw", "processed"):
                for name in a[scope]:
                    counts[f"{scope}_{name}"] += int(a[scope][name] == b[scope][name])
            s, t = (np.array(q["outcome"]["hold"]) for q in (a, b))
            np.add.at(paired, ((s > 0).astype(int), (t > 0).astype(int)), 1)
            counts["attempts"] += len(s)
            counts["hold_time"] += int((s == t).sum())
            counts["goal_code"] += int((x["goal"] == y["goal"]).all(-1).sum())
            counts["start_code"] += int(
                (x["observation"][:, 0] == y["observation"][:, 0]).all(-1).sum()
            )
            for field, eps in (("actions", 0), ("actions", 0.01), ("pose", 0), ("cost", 0)):
                err = np.abs(x[field] - y[field])
                diff = (err if err.ndim == 2 else err.max(axis=2)) > eps
                step = np.where(diff.any(1), diff.argmax(1) + 1, 0)
                name = f"{field}_over_{eps}"
                first.setdefault(name, np.zeros(STEPS + 1, dtype=np.int64))
                first[name] += np.bincount(step, minlength=STEPS + 1)
    if physics:
        exact, pos, yaw, a, b = np.concatenate(replays).T
        return dict(
            source=which["original"]["gpu"],
            replay=torch.cuda.get_device_name(),
            attempts=len(a),
            identical=int(exact.sum()),
            worst_origin_displacement=float(pos.max()),
            worst_angle_degrees=float(yaw.max()),
            origin_error_over_one=int((pos > 1).sum()),
            angle_error_over_one_degree=int((yaw > 1).sum()),
            held_before=int((a > 0).sum()),
            held_after=int((b > 0).sum()),
            changed_time=int((a != b).sum()),
            changed_grade=int(((a > 0) != (b > 0)).sum()),
        )
    return dict(
        runtime=which,
        identical=counts,
        held_original_rows_rerun_columns=paired.tolist(),
        first_difference_zero_means_identical={k: v.tolist() for k, v in first.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physics", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = compare(args.physics)
    if args.out:
        with args.out.open("x") as f:
            f.write(json.dumps(result, indent=2) + "\n")
    else:
        expected = REPORT.with_name("physics.json") if args.physics else REPORT
        require(read(expected) == result, "Replicate changed")
    print(json.dumps(result))
