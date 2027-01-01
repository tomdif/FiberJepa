import numpy as np
import pytest

from experiments.multimodal import omni_v12_light_field as policy


def scene(shape):
    return np.random.default_rng(77712).integers(16, 240, shape, dtype=np.uint8)


@pytest.mark.parametrize("shape", [(112, 112, 3), (224, 224, 3), (147, 211, 3)])
def test_global_with_clipping_and_displacement(shape):
    x = scene(shape)
    x[:64] = 255
    previous = x.copy()
    previous[-20:, -35:] = 0
    raw = np.rint(x * np.array([0.83, 0.56, 0.81]) + np.array([2.0, 6.0, 0.0])).astype(np.uint8)
    copy = raw.copy()
    restored, info = policy.anchor(raw, previous)
    assert info["mode"] == "global" and info["used"]
    assert np.array_equal(raw, copy)
    assert np.abs(restored.astype(float) - x).mean() < 1.25
    assert np.abs(restored[-20:, -35:].astype(float) - previous[-20:, -35:]).mean() > 80


def test_smooth_shift_with_unseen_orientation():
    x = scene((112, 112, 3))
    z = np.clip(0.29 + np.arange(112) / 105.0, 0.37, 0.94).astype(np.float32)
    raw = np.rint(x * z[:, None, None]).astype(np.uint8)
    y, info = policy.anchor(raw, x)
    assert info["used"] and info["mode"] == "local"
    assert abs(y.astype(float) - x).mean() < 6.0
    assert not np.shares_memory(raw, y)


def test_abstain_on_motion_or_unreliable_estimates():
    x = scene((112, 112, 3))
    for y in (x.copy(), np.flipud(x), np.zeros_like(x), np.rint(x * 0.88).astype(np.uint8)):
        u, r = policy.anchor(x, y)
        assert not r["used"] and u is x
    with pytest.raises(ValueError):
        policy.anchor(x, x[1:])
    with pytest.raises(ValueError):
        policy.anchor(x, x.astype(float))
