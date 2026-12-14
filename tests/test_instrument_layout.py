"""Keep motor gains fixed when an expected sensor has no valid reading."""

import pytest
import torch

from fiber.multimodal import Calibration, Config, FiberJEPA
from fiberjepa import instruments, kinematics, trajectory
from fiberjepa.motor import Motor
from fiberjepa.motor_stream import begin


def pair():
    torch.manual_seed(781)
    model = FiberJEPA(Config(width=48, heads=3, slots=4, depth=1, latent=32))
    head = Motor(latent=32)
    cal = {
        "shear": Calibration(
            {"state": [[0.01, 0.1, 1.0], [1.0, 2.0, 1.0]], "touch": [[0.5, 1.0], [0.1, 0.25]]}
        )
    }
    return kinematics.PredictiveSystem(model, head, cal).eval(), instruments.System(
        model, head, cal
    ).eval()


def test_contact_context_separate_from_actuator_map():
    a, b = pair()
    state = torch.randn(4, 3)
    prev = torch.randn(4, 2, 2)
    touch = torch.randn(4, 2)
    plan = torch.randn(4, 8, 2)
    with torch.inference_mode():
        full = b.encode("shear", state, prev, touch=touch)
        blank = a.encode("shear", state, prev)
        view = b.encode("shear", state, prev)
        assert not blank.contact.any() and view.contact.sum() == 8 and not view.touch.any()
        torch.testing.assert_close(blank.latent, view.latent, rtol=0, atol=0)
        torch.testing.assert_close(
            begin(b.motor, full).gain, begin(b.motor, view).gain, rtol=0, atol=0
        )
        torch.testing.assert_close(
            a("shear", state, prev, plan, touch=touch),
            b("shear", state, prev, plan, touch=touch),
            rtol=0,
            atol=0,
        )
        assert not torch.equal(blank.latent, full.latent)
        q = dict(
            calibration="shear",
            state=state[0].tolist(),
            previous=prev[0].tolist(),
            plans=plan[:1].tolist(),
        )
        result = trajectory.compare(a, q, last=True)
        assert result["touch"] == "missing_training_mean"
        expected = b("shear", state[:1], prev[:1], plan[:1]).state[0, -1]
        torch.testing.assert_close(torch.tensor(result["plans"][0]["final"]), expected)
        assert trajectory.compare(b, dict(q, touch=touch[0].tolist()))["touch"] == "measured"


def test_respect_valid_channels_and_reject_bad_shapes():
    _, model = pair()
    actual = model.encode("shear", torch.zeros(2, 3), torch.zeros(2, 2, 2), touch=torch.ones(2, 2))
    before = actual.contact.clone()
    before[0, 0] = False
    partial = actual._replace(contact=before)
    fill = instruments.preserve_layout(partial, 2, torch.full((2, 2), 3.0))
    assert fill.touch[0, 0] == 3
    torch.testing.assert_close(fill.touch[before], actual.touch[before])
    with pytest.raises(ValueError):
        instruments.preserve_layout(partial, 1)
    with pytest.raises(ValueError):
        instruments.preserve_layout(partial, 2, torch.tensor([[1.0, 0.0]]))
    with pytest.raises(ValueError):
        instruments.preserve_layout(partial, 2, torch.full((2, 2), float("nan")))
