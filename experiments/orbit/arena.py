"""Run or replay a camera-only controller in PAARBench's Python 3.9 environment."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from experiments.paarbench.arena import (
    REVISION,
    SEEDS,
    SHAPES,
    N,
    cases,
    digest,
    make_targets,
    read_segments,
    score,
)

LIMIT = 100


def play(targets, ids, stream=None, record=None):
    if (stream is None) == (record is None):
        raise ValueError("Supply commands or ask the image-only process")
    rows = []
    if stream:
        stream.write(np.stack([[t[4], t[5]] for t in targets]).tobytes())
        stream.flush()
    for info, (env, seed, x, _, initial, goal) in zip(ids, targets):
        obs, _ = env.prepare(seed, x)
        if not np.array_equal(obs["visual"], initial):
            raise ValueError("Bad reset")
        rows.append(
            dict(
                **info, start=digest(initial), goal=digest(goal), frames=[], commands=[], checks=[]
            )
        )
    n = len(rows)
    for step in range(LIMIT):
        if stream:
            buf = sys.stdin.buffer.read(n * 8)
            cmd = np.frombuffer(buf, dtype="<f4").reshape(n, 2)
        else:
            cmd = np.array([q["commands"][step] for q in record], dtype="<f4")
        if cmd.shape != (n, 2) or not np.isfinite(cmd).all() or np.abs(cmd).max() > 1.0:
            raise ValueError("Malformed action")
        batch = []
        for row, (env, _, _, goal, _, _), u in zip(rows, targets, cmd):
            obs, _, _, result = env.step(u.copy())
            frame = obs["visual"]
            batch.append(frame)
            row["frames"].append(digest(frame))
            row["commands"].append(u.tolist())
            if (step + 1) % 5 == 0:
                row["checks"].append(score(env, goal, result["state"]))
        if stream and step + 1 < LIMIT:
            # Explicitly send RGB and nothing else. Later actions are required
            # in every row, even if an earlier checkpoint was successful.
            stream.write(np.stack(batch).tobytes())
            stream.flush()
    for row in rows:
        row["first"] = next((5 * i for i, c in enumerate(row["checks"], 1) if c[0]), 0)
        row["action_sha256"] = digest(np.array(row["commands"], dtype="<f4"))
    return rows


def run(out, kind, fit, replay=False, tag="standard"):
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "diff", "--exit-code", "--quiet", "HEAD"], check=True)
    if revision != REVISION:
        raise ValueError("Use PAARBench at the pinned commit")
    stream = None if replay else os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    out.mkdir(exist_ok=True, parents=True)
    count = 8 if kind == "smoke" else N
    shapes = SHAPES if kind == "test" else SHAPES[:4]
    cohorts = SEEDS if kind == "test" else (0,)
    for shape in shapes:
        seg, sha = read_segments(shape)
        for cohort in cohorts:
            name = "plus" if shape == "+" else shape
            filename = out / f"{name}_e{cohort}_s{fit}.json"
            ids = list(cases(seg, cohort, count))
            header = dict(
                revision=revision,
                fit=fit,
                shape=shape,
                cohort=cohort,
                targets=sha,
                kind=kind,
                tag=tag,
            )
            items = make_targets(seg, ids)
            if replay or filename.exists():
                old = json.loads(filename.read_text())
                if old != {**header, "rows": old["rows"], "replayed": True}:
                    raise ValueError("Different run metadata")
                rows = old["rows"]
            else:
                rows = play(items, ids, stream=stream)
            if play(items, ids, record=rows) != rows:
                raise ValueError("Different command replay " + filename.name)
            for env, *_ in items:
                env.close()
            if not filename.exists():
                tmp = filename.with_suffix(".part")
                tmp.write_text(
                    json.dumps(dict(**header, rows=rows, replayed=True), allow_nan=False) + "\n"
                )
                tmp.replace(filename)
            hist = [
                sum(0 < r["first"] <= t for r in rows)
                for t in (10, 15, 20, 25, 30, 40, 50, 75, 100)
            ]
            print("Verified", filename.name, hist, len(rows), file=sys.stderr, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("smoke", "dev", "test"))
    cli.add_argument("--fit", type=int, required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--out", type=Path, required=True)
    run(**vars(cli.parse_args()))
