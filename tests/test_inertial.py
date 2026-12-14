"""Verify the held-person split, sensor clock, deployment masking and optimizer controls."""

import numpy as np
import pytest
import torch

from experiments.multimodal import (
    audit,
    inertial_eval,
    objective,
    streams,
    train,
)
from experiments.multimodal import inertial_data as imu
from fiber.multimodal import Config, FiberJEPA, Signal, encode_text


def test_wisdm_split_is_by_person():
    parts = imu.people()
    names = ("train", "dev", "test")
    assert [len(parts[k]) for k in names] == [33, 9, 9]
    assert set().union(*[set(parts[k]) for k in names]) == set(range(1600, 1651))
    assert parts["watch"] == parts["test"]
    archive = audit.record(streams.DATA / "wisdm" / "index.json")
    for k, v in parts.items():
        assert archive[k]["people"] == v
        assert len(archive[k]["series_by_class"]) == 18
        assert sum(archive[k]["series_by_class"]) == archive[k]["series"]
    assert list(imu.NAMES) == audit.record(streams.DATA / "wisdm" / "labels.json")


def test_causal_clock_no_interpolation():
    t = np.arange(9) * imu.TICK
    a = np.column_stack([np.arange(len(t))] * 3)
    g = t + 10_000_000
    stamps, data = imu.align((t, a), (g, a + 100))
    np.testing.assert_array_equal(stamps, np.arange(1, 9))
    np.testing.assert_array_equal(data[:, 0], stamps)
    np.testing.assert_array_equal(data[:, 3], stamps + 99)
    b = a.copy()
    b[4:] += 200
    _, changed = imu.align((t, a), (g, b + 100))
    np.testing.assert_array_equal(data[:4], changed[:4])
    assert (data[4:] != changed[4:]).any()


def test_bad_packets_break_history_and_never_allocate_a_long_gap():
    t = np.array([0, 1, 2, 1_000_000_000, 1_000_000_001]) * imu.TICK
    a = np.zeros((5, 3), np.float32)
    stamps, data = imu.align((t, a), (t, a))
    assert len(data) <= len(t) * 2
    assert np.diff(stamps).max() > 100_000
    values = np.array(
        [(b"A", 42, 0.0, 1.0, 0.0), (b"A", 42, 0.0, 1.0, 0.0)],
        dtype=[("code", "S1"), ("stamp", "i8"), ("x", "f4"), ("y", "f4"), ("z", "f4")],
    )
    assert len(imu.unique(values, "A")[0]) == 1
    values["y"][1] = 2.0
    with pytest.raises(ValueError):
        imu.unique(values, "A")


def test_new_signal_schema_uses_existing_weights():
    from types import SimpleNamespace

    torch.manual_seed(714)
    model = FiberJEPA(
        Config(
            width=48, heads=2, depth=1, slots=5, latent=24, motion=True, stereo=True, response=True
        )
    )
    initial = {k: v.shape for k, v in model.state_dict().items()}
    ds = SimpleNamespace(name="wisdm", tokens=encode_text(imu.NAMES))
    x = torch.randn(8, 64, 6)
    w = streams.Window({"state": Signal(x)}, None, {"state": torch.randn(8, 3, 6)}, torch.arange(8))
    loss, diag = objective.physical(model, ds, w, torch.rand(8, 6), True, False, True)
    loss.backward()
    assert torch.isfinite(loss) and "state_to_text" in diag and "text_to_state" in diag
    assert model.encoder.sensors.text.bytes.weight.grad.abs().sum() > 0
    assert model.encoder.sensors.vector[0].weight.grad.abs().sum() > 0
    assert initial == {k: v.shape for k, v in model.state_dict().items()}
    k, features = inertial_eval.design(x.numpy())
    assert k.shape == (8, 64 * 6) and features.shape[0] == 8 and np.isfinite(features).all()


def test_clip_diagnostics_defaults():
    args = train.parser().parse_args(["--name", "example"])
    assert args.clip == 1 and args.probe == 0
    assert "wisdm" not in args.domains and "wisdm" in streams.ALL
    args.clip = 0
    with pytest.raises(ValueError, match="Training settings"):
        train.fit(args)
