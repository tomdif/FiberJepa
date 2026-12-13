"""A fresh, separately seeded panel for recovery from unannounced changes."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np

from . import outline_cases
from .actuation import CONDITIONS, witness
from .combined_push import check_source, read_cases, store
from .transcript import DOCS, check, emit, read, sha
from .turn_return import CACHE, GOAL, Arcs, generate, validate

SEED = 37939212
PER = 256
N = 4 * PER
HOME = DOCS / "reversal"
CASES = HOME / "cases.jsonl"
PROOF = HOME / "witness.json"


def cases():
    text = CASES.read_text()
    data = [json.loads(l) for l in text.splitlines()]
    frames = validate(data, PER)
    used = check_source()
    for r in read_cases():
        used.update(r["frames"])
    for shape in outline_cases.SHAPES:
        for r in outline_cases.read_cases(shape):
            used.update(r["frames"] + r["tilted"])
    check(frames.isdisjoint(used), "Duplicate frame")
    check(len({r["seed"] for r in data}) == N, "Repeated reset seed")
    return data, sha(text.encode())


class Draw(Arcs):
    def __init__(self):
        self.source, self.digest = cases()
        with np.load(CACHE / "reversal.npz", allow_pickle=False) as f:
            self.frames_rgb = f["rgb"]
        check(
            self.frames_rgb.shape == (N, 2, 224, 224, 3) and self.frames_rgb.dtype == np.uint8,
            "RGB",
        )
        for r, pair in zip(self.source, self.frames_rgb, strict=True):
            check(r["frames"] == [sha(v.tobytes()) for v in pair], "Render")
        self.rows = np.arange(N) * (GOAL + 1)
        self.episodes = SimpleNamespace(
            ep=np.repeat(np.arange(N), GOAL + 1), st=np.tile(np.arange(GOAL + 1), N)
        )


def verify():
    data, sig = cases()
    doc = read(PROOF)
    check(doc["source"] == sig and set(doc["modes"]) == set(CONDITIONS), "Conditions")
    for k, r in doc["modes"].items():
        check(
            0 < r["maximum"] <= 1
            and len(r["first"]) == N
            and 0 <= min(r["first"]) <= max(r["first"]) <= GOAL,
            "Evidence",
        )
        check(r["solved"] == sum(t > 0 for t in r["first"]), "Solves")
        if k == "nominal":
            check(r["first"] == [v["reached"] for v in data], "Physical solutions")
    return sig


def run(mode):
    if mode == "verify":
        print(N, verify())
        return
    from fiber.evaluate import close_env, make_env

    from .transfer import setup

    setup()
    HOME.mkdir(parents=True, exist_ok=True)
    if mode != "replay":
        env = make_env("pusht")
        try:
            raw = generate(env, SEED, PER)
        finally:
            close_env(env)
        rows, images = zip(*raw, strict=True)
        validate(rows, PER)
        emit(
            CASES,
            "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows),
            mode == "generate" and not CASES.exists(),
        )
        store("reversal", {"rgb": np.stack(images)}, CACHE)
    emit(PROOF, witness(Draw(), CONDITIONS), mode == "generate" and not PROOF.exists())
    print(N, verify())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("generate", "rebuild", "replay", "verify"))
    run(**vars(p.parse_args()))
