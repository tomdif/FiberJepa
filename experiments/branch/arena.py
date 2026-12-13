"""Five open-loop commands per image. Replay using the every-command checker."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from experiments.orbit.arena import LIMIT, play
from experiments.paarbench.arena import REVISION, digest, make_targets, read_segments, score

from .panel import LOCATION, batches, draw, filename


def blocks(targets, ids, stream):
    rows = []
    for info, (env, seed, x, _, initial, goal) in zip(ids, targets):
        obs, _ = env.prepare(seed, x)
        if not np.array_equal(obs["visual"], initial):
            raise ValueError("Reset")
        rows.append(
            dict(
                **info, start=digest(initial), goal=digest(goal), frames=[], commands=[], checks=[]
            )
        )
    stream.write(np.stack([[t[4], t[5]] for t in targets]).tobytes())
    stream.flush()
    n = len(rows)
    for end in range(5, LIMIT + 1, 5):
        buf = sys.stdin.buffer.read(n * 5 * 8)
        cmd = np.frombuffer(buf, dtype="<f4").reshape(n, 5, 2)
        if not np.isfinite(cmd).all() or np.abs(cmd).max() > 1.0:
            raise ValueError("Invalid block")
        frames = []
        for row, (env, _, _, target, _, _), actions in zip(rows, targets, cmd):
            for u in actions:
                obs, _, _, info = env.step(u.copy())
                row["frames"].append(digest(obs["visual"]))
                row["commands"].append(u.tolist())
            row["checks"].append(score(env, target, info["state"]))
            frames.append(obs["visual"])
        if end < LIMIT:
            stream.write(np.stack(frames).tobytes())
            stream.flush()
    for row in rows:
        row["first"] = next((5 * i for i, c in enumerate(row["checks"], 1) if c[0]), 0)
        row["action_sha256"] = digest(np.array(row["commands"], dtype="<f4"))
    return rows


def collect(kind, tag, fit, out, replay=False, slice_id=0, slices=1):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Wrong PAARBench checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], check=True)
    if kind == "fresh" and json.loads(LOCATION.read_text()) != draw():
        raise ValueError("Source selection")
    if not 0 <= slice_id < slices:
        raise ValueError("Incorrect slice")
    stream = None if replay else os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    out.mkdir(parents=True, exist_ok=True)
    for i, (shape, j, ids) in enumerate(batches(kind)):
        if i % slices != slice_id:
            continue
        segments, h = read_segments(shape)
        if not all(
            int(segments[v["index"]]["ep_idx"]) == v["episode"]
            and int(segments[v["index"]]["offset"]) == v["offset"]
            for v in ids
        ):
            raise ValueError("Identifier")
        dest = out / filename(shape, j, fit)
        header = dict(
            revision=REVISION,
            kind=kind,
            tag=tag,
            fit=fit,
            shape=shape,
            group=j,
            targets=h,
            replayed=True,
        )
        if dest.exists() or replay:
            data = json.loads(dest.read_text())
            rows = data.pop("rows")
            receipt = data.pop("opening")
            if data != header or len(receipt) != 64 or len(rows) != len(ids):
                raise ValueError("Run header")
            if not replay:
                continue
        items = make_targets(segments, ids)
        if not replay:
            rows = blocks(items, ids, stream)
            receipt = sys.stdin.buffer.read(32).hex()
            if len(receipt) != 64:
                raise ValueError("Opening SHA")
        if play(items, ids, record=rows) != rows:
            raise ValueError("Different replay")
        for env, *_ in items:
            env.close()
        if not replay:
            tmp = dest.with_suffix(".part")
            with tmp.open("w") as f:
                json.dump(dict(**header, opening=receipt, rows=rows), f, allow_nan=False)
                f.write("\n")
            tmp.replace(dest)
        print("Verified", tag, dest.name, file=sys.stderr, flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("kind", choices=("smoke", "pilot", "public", "fresh"))
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--tag", required=True)
    c.add_argument("--fit", type=int, required=True)
    c.add_argument("--slice-id", type=int, default=0)
    c.add_argument("--slices", type=int, default=1)
    c.add_argument("--replay", action="store_true")
    collect(**vars(c.parse_args()))
