"""A later independent sample, with a feasible command sequence for each control map."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .actuation import CONDITIONS, FOLDER, witness
from .transcript import check, emit, sha
from .turn_return import GOAL, Arcs, generate, read_cases, validate

SEED = 28156313
PER_GROUP = 256
N = PER_GROUP * 4
CASES = FOLDER / "fresh.jsonl"
FEASIBLE = FOLDER / "fresh-check.json"
FRAMES = Path("scratch/turn-return/fresh.npz")


def cases():
    text = CASES.read_text()
    data = [json.loads(line) for line in text.splitlines()]
    frames = validate(data, PER_GROUP)
    seeds = {d["seed"] for d in data}
    check(len(seeds) == N, "Reset")
    for earlier in ("practice", "independent"):
        rows, _ = read_cases(earlier)
        check(frames.isdisjoint(f for q in rows for f in q["frames"]), "Repeated endpoints")
    return data, sha(text.encode())


class Fresh(Arcs):
    def __init__(self):
        self.source, self.digest = cases()
        with np.load(FRAMES, allow_pickle=False) as f:
            self.frames_rgb = f["rgb"]
        check(
            self.frames_rgb.shape == (N, 2, 224, 224, 3) and self.frames_rgb.dtype == np.uint8,
            "RGB shape",
        )
        for c, pair in zip(self.source, self.frames_rgb, strict=True):
            check(c["frames"] == [sha(v.tobytes()) for v in pair], "RGB hash")
        self.rows = np.arange(N) * (GOAL + 1)
        self.episodes = SimpleNamespace(
            ep=np.repeat(np.arange(N), GOAL + 1), st=np.tile(np.arange(GOAL + 1), N)
        )
        self.arr = dict(row=self.rows, episode=np.arange(N), start=np.zeros(N, int))


def verify():
    data, sig = cases()
    manifest = json.loads(FEASIBLE.read_bytes())
    check(sig == manifest["source"] and set(manifest["modes"]) == set(CONDITIONS), "Source")
    for mode in CONDITIONS:
        r = manifest["modes"][mode]
        check(
            0 <= r["maximum"] <= 1
            and len(r["first"]) == N
            and 0 <= min(r["first"]) <= max(r["first"]) <= GOAL,
            "Feasibility",
        )
        check(r["solved"] == sum(t > 0 for t in r["first"]), "Count")
        if mode == "nominal":
            check(r["first"] == [v["reached"] for v in data], "Original witnesses")
    return sig


def run(mode):
    if mode == "verify":
        print(N, verify())
        return
    if mode != "replay":
        from fiber.evaluate import close_env, make_env

        env = make_env("pusht")
        try:
            raw = generate(env, SEED, PER_GROUP)
        finally:
            close_env(env)
        items, frames = zip(*raw, strict=True)
        validate(items, PER_GROUP)
        text = "".join(json.dumps(q, allow_nan=False, separators=(",", ":")) + "\n" for q in items)
        emit(CASES, text, mode == "generate" and not CASES.exists())
        FRAMES.parent.mkdir(parents=True, exist_ok=True)
        if not FRAMES.exists():
            with FRAMES.open("xb") as f:
                np.savez_compressed(f, rgb=np.stack(frames))
    emit(FEASIBLE, witness(Fresh(), CONDITIONS), mode == "generate" and not FEASIBLE.exists())
    print(N, verify())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("generate", "rebuild", "replay", "verify"))
    run(cli.parse_args().mode)
