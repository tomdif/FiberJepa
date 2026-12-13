"""Retain the original simulator, goal reconstruction and replay checks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from experiments.orbit.arena import play
from experiments.paarbench.arena import REVISION, make_targets, read_segments

from .segments import N, create, panel, sets, short


def collect(kind, tag, fit, out, replay=False):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise ValueError("Wrong PAARBench checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], check=True)
    table = panel()
    if table != create()["by_shape"]:
        raise ValueError("Source selection changed")
    stream = None if replay else os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    out.mkdir(parents=True, exist_ok=True)
    for shape, j in sets(kind):
        segments, digest = read_segments(shape)
        ids = table[shape]["cases"][j * N : (j + 1) * N]
        items = make_targets(segments, ids)
        path = out / short(shape, j, fit)
        header = dict(
            revision=REVISION,
            kind=kind,
            shape=shape,
            fit=fit,
            tag=tag,
            targets=digest,
            group=j,
            replayed=True,
        )
        if path.exists() or replay:
            data = json.loads(path.read_text())
            rows = data.pop("rows")
            if data != header:
                raise ValueError("Run header differs")
        else:
            rows = play(items, ids, stream=stream)
        if play(items, ids, record=rows) != rows:
            raise ValueError("Replay differs")
        for env, *_ in items:
            env.close()
        if not path.exists():
            tmp = path.with_suffix(".part")
            with tmp.open("x") as f:
                json.dump(dict(**header, rows=rows), f, allow_nan=False)
                f.write("\n")
            tmp.replace(path)
        print("Verified", tag, path.name, file=sys.stderr, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=["practice", "reserve"])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--fit", type=int, required=True)
    cli.add_argument("--replay", action="store_true")
    collect(**vars(cli.parse_args()))
