"""Determine clockwise orientation on development images without using linguistic labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import command_overlap as co
from . import compass, turn_world
from . import plane_fit as axes
from .download import digest
from .robot_data import ensure, store
from .turn_world import ROOT

LOCK = Path("benchmarks/multimodal/frozen/turn.json")
PLANES = ("motor", "combined", "motor_only")
NAMES = (*PLANES, *co.OPTIONS[len(co.BASE) :])


def sign(field, q):
    projected = field @ q
    area = float(np.linalg.det(projected))
    ensure(np.isfinite(area) and abs(area) > 1.0e-15, "No orientation")
    return 1 if area > 0 else -1


def fit(name):
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device="cpu")
    with np.load(axes.DEV, allow_pickle=False) as w:
        data = axes.extract(pack, dict(w))
    j = data["decoder_diff"].astype(float)
    motor = (j[:, ::2] - j[:, 1::2]).mean(0) / (2 * axes.EPS)
    gradient = data["combined"].mean(0, dtype=np.float64)
    with np.load(co.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as p:
        senses = np.array(
            [sign(gradient if k == "combined" else motor, p[k]) for k in NAMES], np.int8
        )
    store(ROOT / "axes" / (name + ".npz"), motor=motor, gradient=gradient, senses=senses)


def verify(write=False):
    co.seal()
    with np.load(ROOT / "rooms.npz", allow_pickle=False) as w:
        turn_world.check(w)
    meta = dict(
        overlap=digest(co.LOCK),
        world=digest(ROOT / "rooms.npz"),
        models={},
        code={
            f: digest(Path(__file__).with_name(f + ".py"))
            for f in ("turn_fit", "turn_world", "turn_eval")
        },
    )
    for name in compass.NAMES:
        if write:
            fit(name)
        target = ROOT / "axes" / (name + ".npz")
        with (
            np.load(target, allow_pickle=False) as d,
            np.load(co.ROOT / "axes" / (name + ".npz"), allow_pickle=False) as p,
        ):
            np.testing.assert_array_equal(
                d["senses"],
                [sign(d["gradient" if k == "combined" else "motor"], p[k]) for k in NAMES],
            )
        meta["models"][name] = digest(target)
    if write:
        ensure(not LOCK.exists() and not (ROOT / "out").exists(), "Already evaluated")
        LOCK.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    ensure(meta == json.loads(LOCK.read_text()), "Study changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    verify(p.parse_args().write)
