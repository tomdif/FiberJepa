"""A new set of starts for testing the transfer of effect geometry."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import speech_world as room
from .modifier_room import design as timing
from .robot_data import ensure, store

ROOT = Path("results/multimodal/plane")
SEED = 81067131
COUNT = 128


def reserved():
    return {
        tuple(v[2])
        for generator in (room.design, timing)
        for split in ("dev", "test")
        for v in generator(split)
    }


def sample():
    used = reserved()
    rng = np.random.default_rng(SEED)
    out = []
    for i in range(COUNT):
        axis, sign = i % 2, (-1, 1)[(i // 2) % 2]
        while True:
            q = 112 - sign * int(rng.integers(18, 23))
            along = int(rng.integers(45, 180))
            start = np.array([q, along] if axis == 0 else [along, q], np.float32)
            if tuple(start) not in used:
                used.add(tuple(start))
                break
        doors = along + int(rng.integers(16, 21)) * np.array([-1, 1], np.int64)
        out.append((axis, sign, start, doors, int(rng.integers(2**31 - 1)), rng.permutation(8)))
    return out


def check(w):
    points = {tuple(x) for x in w["state"]}
    ensure(len(points) == COUNT and points.isdisjoint(reserved()), "Repeated or reserved point")
    for i, (axis, sign, pos, doors, seed, order) in enumerate(sample()):
        np.testing.assert_array_equal(pos, w["state"][i])
        np.testing.assert_array_equal(doors, w["doors"][i])
        np.testing.assert_array_equal(w["label"][i], 2 * axis + np.arange(2))
        np.testing.assert_array_equal(w["plan"][i], room.programs()[order])
        ensure(
            int(w["seed"][i]) == seed
            and np.all(w["cross"][i] == (room.AXES[w["label"][i], axis] == sign)),
            "Mismatched geometry",
        )
    d = w["trajectory"][:, :, None, :, -1, :] - w["goal"][:, None, :, None, :]
    np.testing.assert_array_equal(w["hit"], np.linalg.norm(d, axis=-1) < room.RADIUS)


def collect():
    layout = sample()
    with patch.object(room, "design", lambda _: layout):
        data = room.collect("fresh")
    check(data)
    store(ROOT / "fresh.npz", **data)


if __name__ == "__main__":
    collect()
