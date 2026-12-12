"""The standalone replay must grade before rounding, including near the threshold."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.transfer.design import ANGLE, HOLD, POSITION, STEPS, wrap
from experiments.transfer.viewer import encode, flags


def test_display_round_trip():
    rng = np.random.default_rng(42)
    actual = rng.uniform(0, 512, size=(8, STEPS, 5))
    actual[..., 4] = rng.uniform(-40, 40, size=(8, STEPS))
    raw = encode(actual)
    assert raw.dtype == np.dtype("<u2")
    assert len(raw.tobytes()) == 8 * STEPS * 10
    points = raw[..., :4].astype(float) / 100 - 32
    assert np.max(np.abs(points - actual[..., :4])) <= 0.005
    angle = raw[..., 4].astype(float) / 10000
    assert np.max(np.abs(wrap(angle - actual[..., 4]))) <= 0.00005


@pytest.mark.parametrize("bad", [-32.1, 624, np.nan, np.inf])
def test_display_overflow_is_rejected(bad):
    x = np.zeros((2, 5))
    x[0, 3] = bad
    with pytest.raises(ValueError, match="display"):
        encode(x)


def test_full_precision_hold_flags():
    d = np.full((3, STEPS), POSITION)
    a = np.full_like(d, ANGLE)
    d[0, 0] = np.nextafter(POSITION, np.inf)
    a[1, -1] = np.nextafter(ANGLE, np.inf)
    d[2, :-HOLD] += 0.00001
    assert flags(d, a).tolist() == [
        2**STEPS - 2,
        2 ** (STEPS - 1) - 1,
        (2**HOLD - 1) << (STEPS - HOLD),
    ]
    with pytest.raises(ValueError):
        flags(d[:, :-1], a)
