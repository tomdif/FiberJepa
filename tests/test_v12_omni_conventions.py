"""No simulator state or domain identity is available at the inference boundary."""

import importlib.util

import pytest
import torch

from experiments.multimodal import omni_v12_alignment as basis
from experiments.multimodal import omni_v12_memory_bias as memory
from experiments.multimodal import omni_v12_orientation as orientation
from experiments.multimodal import omni_v12_returnpulse as short

scipy = pytest.mark.skipif(importlib.util.find_spec("scipy") is None, reason="requires assignment solver")


@scipy
@pytest.mark.parametrize("axes", [1, 2, 5, 8])
def test_identifies_signed_axes_and_does_not_touch_ordinary_axes(axes):
    I = torch.eye(axes)
    perm = -I.roll(1, 0)
    probes = short.probes(axes)
    assert torch.equal(probes[::2], -probes[1::2])
    assert probes.shape == (2 * axes, axes)
    bank = basis.queries(axes, "cpu")[:, 0, :axes]
    for b in [I, perm]:
        target = probes @ b
        # Exact predictions on a synthetic linear action space.
        predicted = bank[None, :, :, None].expand(2 * axes, -1, -1, -1)
        loss, q, energy = basis.interpret(predicted, target[..., None])
        assert (energy > 0).all()
        results, diag = short.identify(probes, loss, q, target)
        torch.testing.assert_close(results["guard"], b)
        assert diag["changed"] == bool((b != I).any())
        l, meta = basis.fit(probes.repeat(2, 1), loss.repeat(2, 1), q.repeat(2, 1))
        torch.testing.assert_close(l["guard"], b)
        assert meta["decision"] == diag["changed"]


@scipy
def test_visual_null_response_is_finite_and_abstains():
    pulse = short.probes(5)
    p = torch.zeros(10, 10, 3, 2)
    l, v, e = basis.interpret(p, p[:, 0])
    assert torch.isfinite(v).all() and e.count_nonzero() == 0
    estimates, out = short.identify(pulse, l, v, v * 0)
    assert not out["changed"]
    assert torch.equal(estimates["guard"], torch.eye(5))
    assert all(torch.isfinite(z).all() for z in estimates.values())


@pytest.mark.parametrize("raw", range(8))
def test_camera_correction_preserves_channels(raw):
    x = torch.arange(2 * 5 * 5 * 3).reshape(2, 5, 5, 3)
    y = orientation.transform(x, raw)
    torch.testing.assert_close(orientation.transform(y, orientation.inverse(raw)), x)
    assert len({orientation.transform(x, j).numpy().tobytes() for j in range(8)}) == 8
    assert torch.equal(x.sum(dim=(1, 2)), y.sum(dim=(1, 2)))


def test_image_convention_gate_does_not_switch_on_small_difference():
    rows = [dict(reconstruction=1.0, forecast=1.0, copy=1.0) for _ in range(8)]
    rows[3]["reconstruction"] = 0.98
    assert set(orientation.pick(rows).values()) == {0}
    rows[3]["reconstruction"] = 0.7
    assert orientation.pick(rows) == dict(plain=0, appearance=3, motion=0, joint=3)


def test_memory_uses_observed_error_only_after_execution():
    m = memory.History()
    z = torch.ones(1, 4, 8)
    g = torch.zeros_like(z)
    cmd = torch.zeros(4, 8)
    m.observe(z, g)
    assert not m.excess
    m.record(z, cmd, g[0])
    assert not m.excess
    for j in range(3):
        m.observe(z, g)
        assert len(m.excess) == j + 1 and m.excess[-1] > 0.9
        if j < 2:
            m.record(z, cmd, g[0])
    controls = torch.stack([cmd, cmd + 1, cmd - 1])
    candidates = torch.ones(3, 4, 4, 8)
    cost = torch.tensor([1.0, 1.03, 1.12])
    assert m.adjust(z, controls, candidates, cost, "plain").argmin() == 0
    new = m.adjust(z, controls, candidates, cost, "errors")
    assert new.argmin() == 1 and new[2].isinf()
    torch.testing.assert_close(
        m.adjust(z, controls, candidates, cost, "repel") - cost, torch.full_like(cost, 1.5 * cost.mean())
    )
    assert len(m.visited) == 1


def test_exact_prediction_never_generates_failure_bias():
    m = memory.History()
    cmd = torch.ones(4, 8)
    z = torch.ones(1, 4, 3)
    for _ in range(6):
        m.observe(z, z * 0)
        m.record(z, cmd, z[0])
    assert torch.stack(m.excess).count_nonzero() == 0
