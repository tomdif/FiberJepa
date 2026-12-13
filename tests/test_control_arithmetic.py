"""Check the host-independent 64-bit inputs used in the simulator replays."""

import numpy as np
import pytest

from experiments.shared.actuation import apply, sha, transform

EXPECTED = {
    "nominal": "66e24ff01f213f2b5d45a6b34c270f1b5f403dd535f80e14c1388ba60f4d74bf",
    "gain": "eaac33330bc13c99b2705e6138af312c35aa976812d1fad113da84dc8435a4a2",
    "rotation": "67f70ed9f9aefcbc5f925f6e13adc77f5bcbfbb02b11e3ed2ae8277193a1c6f5",
    "shift": "bd5d8393c30a1c3135db83f4a5f666c810094eab581940d2dfc0d0122a7255f3",
}


@pytest.mark.parametrize("mode", EXPECTED)
def test_frozen_binary64_stream(mode):
    actions = np.random.default_rng(28539).uniform(-1, 1, (90, 2)).astype("<f4")
    values = np.stack([apply(actions, mode, i) for i in range(4)])
    assert sha(values.astype("<f8").tobytes()) == EXPECTED[mode]
    assert np.max(np.abs(values)) <= 1.0
    for i in range(4):
        for t in (0, 39, 40, 89):
            assert np.array_equal(transform(actions[t], mode, i, t), values[i, t])
    with pytest.raises(ValueError):
        transform(actions[-1], mode, 1, 90)
