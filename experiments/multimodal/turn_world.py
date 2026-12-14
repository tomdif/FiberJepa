"""Draw held-out physical layouts and replay them before projecting any hidden state."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from . import compass_world as cw
from . import speech_world as room
from .robot_data import ensure, store

ROOT = cw.ROOT.parent / "turn"
COUNT = 256
SEED = 56178321
SPEECH_SEED = 6518931


def design():
    used = cw.reserved() | {tuple(z[2]) for z in cw.sample()}
    rng = np.random.default_rng(SEED)
    cases = []
    for i in range(COUNT):
        axis, sign = i % 2, (-1, 1)[(i // 2) % 2]
        # Draw from the remaining grid without replacement.
        available = []
        for a in range(18, 23):
            for b in range(45, 180):
                q = 112 - sign * a
                pt = (q, b) if axis == 0 else (b, q)
                if pt not in used:
                    available.append(pt)
        start = available[int(rng.integers(len(available)))]
        used.add(start)
        along = start[1 - axis]
        doors = along + int(rng.integers(16, 21)) * np.array([-1, 1], np.int64)
        cases.append(
            (
                axis,
                sign,
                np.asarray(start, np.float32),
                doors,
                int(rng.integers(2**31 - 1)),
                rng.permutation(8),
            )
        )
    return cases


def check(w):
    ensure(len(w["state"]) == COUNT and w["images"].shape == (COUNT, 2, 64, 64, 3), "Missing rooms")
    for i, (axis, sign, start, doors, seed, perm) in enumerate(design()):
        np.testing.assert_array_equal(w["state"][i], start)
        np.testing.assert_array_equal(w["plan"][i], room.programs()[perm])
        np.testing.assert_array_equal(w["doors"][i], doors)
        np.testing.assert_array_equal(w["label"][i], 2 * axis + np.arange(2))
        np.testing.assert_array_equal(
            w["goal"][i], start + room.DISTANCE * room.AXES[w["label"][i]]
        )
        ensure(
            int(w["seed"][i]) == seed
            and np.all(w["cross"][i] == (room.AXES[w["label"][i], axis] == sign)),
            "Unexpected world",
        )
    d = w["trajectory"][:, :, None, :, -1] - w["goal"][:, None, :, None, :]
    np.testing.assert_array_equal(w["hit"], np.linalg.norm(d, axis=-1) < room.RADIUS)


def collect():
    cases = design()
    with patch.object(room, "design", lambda _: cases):
        result = room.collect("turn")
    check(result)
    store(ROOT / "rooms.npz", **result)


if __name__ == "__main__":
    collect()
