"""Control and isolation checks for phase prediction, recovery and calibration."""

import importlib.util

import numpy as np
import pytest
import torch

from experiments.multimodal import omni_v12_droid_response as response
from experiments.multimodal import omni_v12_piper_servo as servo
from experiments.multimodal import omni_v12_piper_timing as timing

bench = pytest.mark.skipif(
    any(importlib.util.find_spec(k) is None for k in ("h5py", "hdf5plugin", "omegaconf")),
    reason="benchmark environment",
)


@bench
def test_integral_boundary_reads_previous_actions_only():
    from experiments.multimodal import omni_v12_pfi_harmonic as h

    a = torch.arange(2 * 40 * 2).reshape(2, 40, 2).float()
    i = torch.tensor([[0, 1, 5], [7, 16, 40]])
    y = h.boundary(a, i)
    assert y.shape == (2, 3, h.LAG, 2)
    for b, row in enumerate(i):
        for j, t in enumerate(row):
            x = a[b, max(0, t.item() - h.LAG) : t].flip(0)
            assert torch.equal(y[b, j, : len(x)], x)
            assert not torch.any(y[b, j, len(x) :])


@bench
def test_phase_composition_and_inverse():
    from experiments.multimodal import omni_v12_pfi_harmonic as h

    data = torch.randn(8, 2, 2)
    theta = torch.randn(8, 2)
    back = h.advance(h.advance(data, theta), -theta)
    torch.testing.assert_close(data, back)
    model = h.Harmonic()
    zero = torch.zeros(8, h.LAG, 2)
    torch.testing.assert_close(model.predict(data, theta, zero), h.advance(data, theta * model.rate()))
    assert torch.all((model.rate() > 0.1) & (model.rate() < 0.33))


@bench
def test_phase_return_preserves_initial_attempt():
    from experiments.multimodal.omni_v12_pfi_echo import revisit

    impulses = np.zeros((25, 2), np.float32)
    impulses[:4, 0] = 0.75
    for name in ["echo", "solo", "reverse", "lagged"]:
        out = revisit(impulses, name)
        assert np.array_equal(impulses[:10], out[:10])
        assert abs(out).max() <= 1 and out.shape == impulses.shape
        assert (out[10, 0] > 0) == (name == "reverse")
    impulses[10] = 0.0001
    assert np.array_equal(revisit(impulses, "echo"), impulses)
    impulses.fill(0)
    assert np.array_equal(revisit(impulses, "solo"), impulses)


@bench
def test_support_translation_cancels():
    from experiments.multimodal.omni_v12_pfi_support import residual

    u = np.zeros((25, 5))
    u[:, 2] = 0.30
    slope = np.array([1.0, -0.5])
    motion = np.array([-7.0, 3.5, 7.0])
    drift = np.zeros(3)
    for base in [np.ones(3), np.array([15.0, 2.0, 7.0])]:
        np.testing.assert_allclose(residual(u, base, motion + base, slope, drift), [0.0, 0.0, 0.02])


@bench
def test_reacher_restart_native_seed():
    from experiments.multimodal.omni_v12_pfi_revisit import frozen

    def extract():
        return {}, {"x": 0}, [1]

    state, goal, value = frozen(extract, {"reset": 12345})()
    assert type(state["seed"][0]) is int and state["seed"][0] == 12345
    assert goal == {"x": 0} and value == [1]


def test_disjoint_calibration_and_query():
    for length in [73, 85, 135, 159, 300, 301, 2000]:
        for uid in ["f" * 32, "0" * 32, "13986a" * 6]:
            *support, start, end = response.query(uid, length)
            assert start - max(support) >= 12 and end - start == 36 and end < length


def test_identical_wrist_features_give_no_correction():
    x = np.random.default_rng(6).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    y = np.roll(x, 4, axis=0)
    assert np.array_equal(servo.field(x, x), np.zeros(192))
    np.testing.assert_allclose(servo.field(x, y), -servo.field(y, x), atol=1e-10)


@pytest.mark.parametrize("side", [0, 7])
def test_retiming_and_grasp_integrity(side):
    u = np.zeros((1738, 14))
    u[:, side + 6] = 0.089
    u[350:390, side + 6] = np.linspace(0.089, 0, 40)
    u[390:1150, side + 6] = 0
    u[1150:1180, side + 6] = np.linspace(0, 0.089, 30)
    u[:, side] = np.sin(np.arange(len(u)) * 0.004)
    v = servo.adjust(u, 300, np.ones(14) * 2, 0.86, 3500)
    assert np.array_equal(v[:301], u[:301]) and np.array_equal(v[-1], u[-1])
    assert np.max(abs(np.diff(v - u, axis=0))) <= 0.00281
    assert np.array_equal(v[:, [6, 13]], u[:, [6, 13]])
    assert np.array_equal(v[:, 7 - side : 14 - side], u[:, 7 - side : 14 - side])
    for name in ["select", "lift", "land", "gentle", "pinch", "rest", "loosen"]:
        z = timing.retime(u, name)
        assert len(u) <= len(z) < 3500 and np.array_equal(z[:390], u[:390])
        assert np.array_equal(z[-1], u[-1])
        assert np.all(abs(np.diff(z, axis=0)).max(0) <= abs(np.diff(u, axis=0)).max(0) + 1e-8)
