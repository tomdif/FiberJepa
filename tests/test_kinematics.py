"""Compare public, training and iterative forecasts. No recorded trajectories required."""

import json

import numpy as np
import pytest
import torch

from experiments.multimodal import motor_data
from experiments.packing import kinetic, kinetic_study
from fiber.multimodal import Calibration, Config, FiberJEPA
from fiberjepa import kinematics, motor, motor_stream


def small(mode):
    torch.manual_seed(1892)
    world = FiberJEPA(Config(width=48, heads=3, slots=4, depth=1, latent=32, decoder_depth=1))
    norm = Calibration({"state": [[0.0] * 12, [1.0] * 12], "touch": [[0.4], [0.08]]})
    return kinematics.PredictiveSystem(world, motor.Motor(mode, latent=32), {"cube": norm}).eval()


@pytest.mark.parametrize("mode", ("numeric", "physical", "joint", "teacher", "plain", "shuffled"))
def test_cursor_matches_batched_training(mode):
    net = small(mode)
    x = torch.randn(4, 12)
    measured = torch.rand(4, 12) > 0.2
    x[~measured] = torch.nan
    old = torch.randn(4, 2, 5)
    u = torch.randn(4, 8, 5)
    t = torch.rand(4, 1)
    frame = torch.randint(256, (4, 64, 64, 3), dtype=torch.uint8)
    enabled = torch.tensor([False, False, True, True])
    args = dict(visible=measured, touch=t, frame=frame, available=enabled)
    with torch.inference_mode():
        obs = net.encode("cube", x, old, **args)
        orig, _ = motor_data.features(
            net.world, x, measured, (t - 0.4) / 0.08, old, u, frame, enabled, reference=False
        )
        torch.testing.assert_close(obs, orig)
        response = net("cube", x, old, u, **args)
        direct = net.motor(orig, u)
        cursor = motor_stream.begin(net.motor, obs)
        steps = []
        for a in u.unbind(1):
            before = cursor.memory.clone()
            motor_stream.advance(net.motor, cursor, motor.strip(-a))
            torch.testing.assert_close(cursor.memory, before)
            change, cursor = motor_stream.advance(net.motor, cursor, motor.strip(a))
            steps.append(change)
        torch.testing.assert_close(
            torch.stack(steps, 1).cumsum(1), direct.change, rtol=1e-5, atol=2e-6
        )
        torch.testing.assert_close(
            response.state,
            (x[:, None] + direct.change[:, :, :12]).masked_fill(~measured[:, None], 0),
        )
        assert torch.isfinite(response.state).all()
        torch.testing.assert_close(response.embedding, direct.target)


def test_sensor_schema_and_turn():
    x = np.ones((2, 19))
    x[0, 15:17] = [0, -1]
    x[1, 15:17] = [-1, 0]
    x[:, 17] = 1.5
    state, seen, t = kinetic.fields(x)
    torch.testing.assert_close(state[0, :5], torch.tensor([0.525, 0.1, 0.1, -np.pi / 2, 0.5]))
    assert not seen[:, 5].any() and seen.sum() == 22 and t.shape == (2, 1)
    net = small("joint")
    u = torch.randn(2, 8, 5)
    with pytest.raises(ValueError):
        net("cube", state, u[:, :2], u[:, :, :4])
    with pytest.raises(ValueError):
        net("cube", state, u[:, :2], u, touch=t, visible=~torch.ones_like(seen))
    with pytest.raises(ValueError):
        net("cube", state, u[:, :2], u * torch.nan)
    with pytest.raises(ValueError):
        net("cube", state, u[:, :2], u, frame=torch.randn(2, 64, 64, 3))


def test_registered_interface():
    spec = json.loads(kinetic_study.LOCK.read_text())
    assert spec["system"] == kinetic.SHA
    assert len(set(spec["motor"].values())) == 3
    assert spec["parent"] == kinetic_study.base.verify()
    for k, h in spec["files"].items():
        assert kinetic.p.digest(k) == h
