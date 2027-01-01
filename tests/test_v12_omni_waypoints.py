"""Transfer safeguards independent of the GPU and simulator."""

import numpy as np
import pytest
import torch

for key in ["h5py", "hdf5plugin", "omegaconf"]:
    pytest.importorskip(key)
from experiments.multimodal import omni_v12_halves as view
from experiments.multimodal import omni_v12_integral_eval as base
from experiments.multimodal import omni_v12_slope as slope
from experiments.multimodal import omni_v12_via_eval as via
from experiments.multimodal import omni_v12_wider as width


def test_unseen_frames_are_outside_both_views():
    frames = np.arange(64).reshape(-1, 1, 1, 1)
    starts = np.array([0, 24, 48])
    samples = view.split_observed(frames, starts)
    assert samples.shape == (6, 4, 1, 1, 1)
    for i, j in enumerate(starts):
        assert samples[i * 2 : i * 2 + 2].flatten().tolist() == list(range(j, j + 8))
        frames[j + 8 : j + 16] = -1
    assert torch.equal(samples, view.split_observed(frames, starts))


def test_signed_response_and_past_only_features():
    class Fake:
        def encode_video(self, tokens):
            return None, tokens.mean(1)

    g = torch.Generator().manual_seed(73)
    tokens = torch.randn(9, 16, 18, generator=g)
    act = torch.randn(9, 4, 8, generator=g)
    mask = torch.zeros(9, 8)
    mask[:, :3] = 1.0
    a = slope.features(Fake(), tokens, act, mask)
    b = slope.features(Fake(), tokens.flip(1), act, mask)
    for k in a:
        sign = -1 if k in ["outer", "inner", "difference"] else 1
        torch.testing.assert_close(a[k], sign * b[k])
    assert not a["commands"].reshape(9, 4, 8)[:, :, 3:].any()
    assert "target" not in a
    a["target"] = torch.randn(9, 18, generator=g)
    fit = next(slope.solve(a, torch.arange(9), "kinetic", [0.025]))
    z = slope.predict(a, fit)
    a.pop("target")
    torch.testing.assert_close(z, slope.predict(a, fit))
    assert torch.isfinite(z).all()


def test_orthogonal_motion():
    x = torch.randn(8, 64)
    u = torch.randn_like(x)
    tangent = slope.tangent(x, u)
    assert (x * tangent).sum(1).abs().max() < 1.0e-5
    torch.testing.assert_close(slope.tangent(x, u + 2 * x), tangent, atol=3.0e-6, rtol=1.0e-5)
    assert torch.equal(slope.tangent(torch.zeros_like(x), u), u)


def test_equal_cost_and_immutable_budget():
    config = dict(k_samples=384, flow_samples=80, cem_rounds=3)
    other = width.expand(config)
    assert config["k_samples"] == 384 and width.method.PREFIX == 28
    assert other["flow_samples"] == config["flow_samples"]
    assert config["k_samples"] * 3 + 24 * 3 == other["k_samples"] * 3
    with pytest.raises(AssertionError):
        width.expand(dict(config, flow_samples=10))


def test_ordered_path_requires_both_costs_to_improve():
    goals = torch.zeros(1, 2)
    path = torch.zeros(1, 5, 2)
    z = torch.ones(2, 5, 2)
    assert via.select_action(z, goals, path) == 0
    z[1] *= 0.6
    assert via.select_action(z, goals, path) == 1
    assert via.select_action(z, goals, torch.ones_like(path)) == 0
    assert via.select_action(z.flip(0), goals, path) == 0
    b = via.shared.endpoints(goals, goals + 1)
    torch.testing.assert_close(b[0, :, 0], torch.arange(1, 5) / 5)
    torch.testing.assert_close(via.shared.endpoints(goals + 1, goals), b.flip(1))


@pytest.mark.parametrize("dim", [2, 5])
def test_shared_guard_preserves_first_decision_and_reset(dim):
    torch.manual_seed(213 + dim)
    net = via.shared.build("waypoints").eval()
    old = base.Universal(net, dim, "roll")
    safe = via.Universal(net, dim, "guard")
    x, g, y = np.random.default_rng(735).integers(256, size=(3, 224, 224, 3), dtype=np.uint8)
    old.reset(g)
    safe.reset(g)
    expected = old.decide(x)
    assert np.array_equal(safe.decide(x), expected)
    second = safe.decide(y)
    assert second.shape == (25, dim) and not safe.prev[:, :, dim:].any()
    assert np.isfinite(second).all() and abs(second).max() <= 1
    safe.reset(g)
    assert np.array_equal(safe.decide(x), expected)
    assert np.array_equal(safe.decide(y), second)
