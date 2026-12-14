"""Two independent sets of 153 simulator starts with the earlier 16-path and door protocols."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from . import speech_world as room
from . import transfer_world as old
from .robot_data import ensure, store

ROOT = old.ROOT.parent / "harmonic"
COUNT = 153
SEED = 89163151


def exclusions():
    return old.used() | {tuple(x[2]) for x in old.doors()} | {tuple(x[1]) for x in old.circle()}


def design():
    reserved = exclusions()
    rng = np.random.default_rng(SEED)
    doors = []
    circle = []
    for j in range(COUNT):
        axis = j % 2
        sign = (-1, 1)[j // 2 % 2]
        for free in (False, True):
            options = []
            for a in (51,) if free else range(18, 23):
                for b in range(62, 163) if free else range(45, 180):
                    pt = (112 - sign * a, b)[:: 1 - 2 * axis]
                    if pt not in reserved:
                        options.append(pt)
            ensure(options, "Exhausted free points")
            pt = options[int(rng.integers(len(options)))]
            reserved.add(pt)
            x = np.asarray(pt, np.float32)
            along = pt[1 - axis]
            seed = int(rng.integers(2**31 - 1))
            if free:
                circle.append((axis, x, along, seed, rng.permutation(16)))
            else:
                places = along + int(rng.integers(16, 21)) * np.array([-1, 1], np.int64)
                doors.append((axis, sign, x, places, seed, rng.permutation(8)))
    return doors, circle


def verify(doors, circle, cases=None):
    designs = design() if cases is None else cases
    reserved = exclusions()
    new = {tuple(x) for a in (doors, circle) for x in a["state"]}
    ensure(len(new) == 2 * COUNT and new.isdisjoint(reserved), "Repeated start")
    with (
        patch.object(old, "COUNT", COUNT),
        patch.object(old, "used", lambda: reserved),
        patch.object(old, "doors", lambda: designs[0]),
        patch.object(old, "circle", lambda: designs[1]),
    ):
        old.check(doors, circle)
    for k, (axis, sign, *_) in enumerate(designs[0]):
        np.testing.assert_array_equal(doors["cross"][k], room.AXES[doors["label"][k], axis] == sign)
    np.testing.assert_array_equal(
        doors["hit"].sum(-1), np.broadcast_to(2 - doors["cross"][:, None, :], (COUNT, 2, 2))
    )


def collect():
    cases = design()
    with patch.object(room, "design", lambda _: cases[0]):
        doors = room.collect("harmonic")
    with patch.object(old, "circle", lambda: iter(cases[1])):
        circle = old.open_cases()
    verify(doors, circle, cases)
    store(ROOT / "doors.npz", **doors)
    store(ROOT / "circle.npz", **circle)


if __name__ == "__main__":
    collect()
