"""Simulator process in PAARBench's locked Python environment.

Read targets only here. The other process sees two RGB images, then only
updated current images. No target action, state, identifier or grade is sent.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

REVISION = "0695d8e0649575ecc025a802a4ba0c9de0da4824"
SHAPES = ("T", "L", "Z", "+", "I", "small_tee", "square")
SEEDS = (100, 200, 300)
N = 50


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Segments(pickle.Unpickler):
    """Only the three NumPy primitives in the hash-checked target files."""

    def find_class(self, module, name):
        return {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }[module, name]


def read_segments(shape):
    path = Path(f"data/pushobj_eval/val_{shape}/plan_targets.pkl")
    hashes = {
        name: sha
        for sha, name in (
            line.split() for line in Path("TARGETS.sha256").read_text().splitlines() if line.strip()
        )
    }
    raw = path.read_bytes()
    if digest(raw) != hashes[str(path)]:
        raise ValueError(f"Corrupt targets for {shape}")
    blob = Segments(io.BytesIO(raw)).load()
    if (
        blob["traj_len"] != 25
        or len(blob["segments"]) != 1000
        or any(s["shape"] != shape for s in blob["segments"])
    ):
        raise ValueError("Segment release changed")
    return blob["segments"], digest(raw)


def cases(segments, cohort, count=N):
    # The same random.sample as plan.py, with the original 50-slot seed rule.
    indices = random.Random(cohort).sample(range(len(segments)), N)
    selected = random.Random(0).sample(range(len(segments)), N)
    origins = {int(segments[j]["ep_idx"]) for j in selected}
    for local, j in enumerate(indices[:count]):
        seg = segments[j]
        episode = int(seg["ep_idx"])
        yield dict(
            local=local,
            index=j,
            episode=episode,
            offset=int(seg["offset"]),
            shared_episode=episode in origins,
            shared_segment=j in selected,
            environment_seed=cohort * N + local + 1,
        )


def make_targets(segments, ids):
    from env.pusht.pusht_wrapper import PushTWrapper

    targets = []
    for row in ids:
        seg = segments[row["index"]]
        world = PushTWrapper(with_velocity=True, with_target=True)
        world.update_env(dict(shape=seg["shape"]))
        seed = row["environment_seed"]
        x = np.asarray(seg["states"][0], np.float32)
        if len(x) == 5:
            x = np.r_[x, np.zeros(2, np.float32)]
        if x.shape != (7,):
            raise ValueError("Expected 7 state values")
        # Use the official rollout to reconstruct the goal, including the
        # state update at reset. Stored end states are not used as targets.
        demos = np.asarray(seg["actions"], np.float32) / 100.0
        obs, state = world.rollout(seed, x, demos)
        if obs["visual"].shape != (26, 224, 224, 3) or obs["visual"].dtype != np.uint8:
            raise ValueError("Unexpected camera input")
        first, last = obs["visual"][[0, -1]].copy()
        targets.append((world, seed, x, state[-1].copy(), first, last))
    return targets


def score(world, goal, x):
    grade = world.eval_state(goal, x)
    dp = float(np.linalg.norm(goal[:2] - x[:2]))
    db = float(np.linalg.norm(goal[2:4] - x[2:4]))
    delta = float(abs(x[4] - goal[4]))
    theta = min(delta, 2 * np.pi - delta)
    if not (0 <= theta <= np.pi) or bool(grade["success"]) != (
        np.hypot(dp, db) < 20 and theta < np.pi / 9
    ):
        raise ValueError("Independent check of the upstream predicate failed")
    return [bool(grade["success"]), dp, db, float(theta), float(grade["state_dist"])]


def run(targets, ids, pipe=None, record=None):
    if (pipe is None) == (record is None):
        raise ValueError("Supply a policy or a trace to replay")
    if pipe:
        pipe.write(np.stack([[t[4], t[5]] for t in targets]).tobytes())
        pipe.flush()
    rows = []
    for attributes, (world, seed, x, goal, start, end) in zip(ids, targets):
        obs, _ = world.prepare(seed, x)
        if not np.array_equal(obs["visual"], start):
            raise ValueError("Reset did not reproduce the start")
        rows.append(
            dict(**attributes, start=digest(start), goal=digest(end), checks=[], commands=[])
        )
    count = len(targets)
    for block in range(4):
        if pipe:
            data = sys.stdin.buffer.read(count * 25 * 2 * 4)
            actions = np.frombuffer(data, dtype="<f4").reshape(count, 25, 2)
        else:
            actions = np.asarray(
                [r["commands"][25 * block : 25 * (block + 1)] for r in record], dtype="<f4"
            )
        if not np.isfinite(actions).all() or actions.shape != (count, 25, 2):
            raise ValueError("Invalid controls")
        frames = []
        for j, (world, _, _, goal, _, _) in enumerate(targets):
            for k, u in enumerate(actions[j], 1):
                obs, _, _, info = world.step(u.copy())
                if k % 5 == 0:
                    rows[j]["checks"].append(score(world, goal, info["state"]))
            rows[j]["commands"].extend(actions[j].tolist())
            frames.append(obs["visual"])
        if pipe and block < 3:
            pipe.write(np.stack(frames).tobytes())
            pipe.flush()
    for row in rows:
        row["first"] = next((5 * i for i, x in enumerate(row["checks"], 1) if x[0]), 0)
        row["action_sha256"] = digest(np.array(row["commands"], dtype="<f4"))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("index", "smoke", "run", "replay"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fit", type=int, choices=(0, 42, 3072))
    args = p.parse_args()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Wrong PAARBench revision")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--quiet"], check=True)
    if args.mode == "index":
        items = {}
        for shape in SHAPES:
            seg, sha = read_segments(shape)
            items[shape] = dict(
                sha256=sha, cases={key: list(cases(seg, key)) for key in (0, *SEEDS)}
            )
        with args.out.open("x") as f:
            json.dump(items, f, indent=1)
            f.write("\n")
        return
    if args.fit is None:
        raise ValueError("Specify the training seed")
    stream = os.fdopen(os.dup(1), "wb") if args.mode != "replay" else None
    os.dup2(2, 1)
    smoke = args.mode == "smoke"
    args.out.mkdir(parents=True, exist_ok=True)
    for shape in ("T",) if smoke else SHAPES:
        segments, sha = read_segments(shape)
        for cohort in (0,) if smoke else SEEDS:
            ids = list(cases(segments, cohort, 4 if smoke else N))
            filename = args.out / f"{shape}_e{cohort}_s{args.fit}.json"
            header = dict(revision=REVISION, shape=shape, cohort=cohort, fit=args.fit, targets=sha)
            targets = make_targets(segments, ids)
            if args.mode == "replay" or filename.exists():
                old = json.loads(filename.read_text())
                if old != {**header, "rows": old["rows"], "replayed": True}:
                    raise ValueError("Run metadata changed")
                rows = old["rows"]
            else:
                rows = run(targets, ids, pipe=stream)
            repeated = run(targets, ids, record=rows)
            if repeated != rows:
                raise ValueError(f"Command replay differed for {filename.name}")
            for t in targets:
                t[0].close()
            if not filename.exists():
                tmp = filename.with_suffix(".part")
                tmp.write_text(
                    json.dumps({**header, "rows": rows, "replayed": True}, allow_nan=False) + "\n"
                )
                tmp.replace(filename)
            print(
                "Verified", filename.name, "with", len(rows), "replays", file=sys.stderr, flush=True
            )


if __name__ == "__main__":
    main()
