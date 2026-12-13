"""The offline browser uses rounded poses but exact frame-by-frame grades."""

import numpy as np
import pytest

from experiments.tempo.viewer import block, pack_track
from experiments.transfer.design import Body


def test_roundoff_cannot_turn_a_near_miss_into_a_completed_hold():
    body = Body(100, 33, 50, 60, 4)
    cases = np.zeros((2, 2, 5))
    cases[:, 1, 2:4] = 221.0
    pose = np.zeros((2, 25, 3))
    pose[:, :, :2] = 221.0 - body.com
    pose[:, :, 0] += 20.0
    pose[1, ::9, 0] += 0.0002
    data = dict(
        pose=pose,
        pusher=np.full((2, 25, 2), 189.0),
        brake=np.zeros((2, 25), bool),
        override=np.zeros((2, 25), bool),
    )
    data["brake"][1, 4:8] = True
    data["override"][0, 21] = True
    frames, mask, scores = pack_track(cases, body, data)
    np.testing.assert_array_equal(frames[0], frames[1])
    np.testing.assert_array_equal(scores, [[1, 10], [2, -1]])
    assert mask[1, 0] == 0 and mask[1, 5] == 3 and mask[0, 21] == 5


@pytest.mark.parametrize("n", [25, 100])
def test_browser_deltas_are_little_endian_and_reset_for_every_sequence(n):
    rng = np.random.default_rng(29210)
    bits = rng.integers(0, 8, (40, 3, n), np.uint8)
    states = rng.integers(0, 65536, (*bits.shape, 5), np.uint16)
    p = block(states, bits)
    assert len(p) == 11 * bits.size
    coordinates = np.frombuffer(p[: 10 * bits.size], dtype="<u2").reshape(40, 3, 5, n)
    actual = np.cumsum(coordinates, axis=-1, dtype=np.uint16).swapaxes(-1, -2)
    np.testing.assert_array_equal(states, actual)
    np.testing.assert_array_equal(
        bits, np.frombuffer(p[-bits.size :], np.uint8).reshape(bits.shape)
    )
    with pytest.raises(ValueError):
        block(states, bits + 8)
