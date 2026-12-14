"""The fine-motion readout must never feed into latent predictions or other rows."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.multimodal import refine, shear, streams
from fiber.multimodal import Config, FiberJEPA, Query, Signal, predict_batch
from fiber.multimodal.refinement import Refiner

CFG = Config(
    width=48, heads=2, depth=1, slots=4, latent=24, response=True, motion=True, stereo=True
)


def pair(mode):
    torch.manual_seed(591)
    parent = FiberJEPA(CFG).eval()
    other = FiberJEPA(replace(CFG, refinement=mode)).eval()
    other.load_state_dict(parent.state_dict(), strict=False)
    return parent, other


@pytest.mark.parametrize("mode", ["local", "latent"])
def test_refinement_is_numeric_only_and_prefix_causal(mode):
    base, model = pair(mode)
    obs = {"state": Signal(torch.randn(3, 3, 6)), "touch": Signal(torch.randn(3, 3, 2))}
    plan = torch.randn(3, 8, 4, requires_grad=True)
    ask = [
        ("state", 0),
        ("state", 1),
        ("touch", 4),
        ("action", 8),
        ("text", 0),
        ("rgb", 8),
        ("state", 8),
    ]
    first = base(obs, ask, plan)
    next_ = model(obs, ask, plan)
    torch.testing.assert_close(first.latent, next_.latent, rtol=0, atol=0)
    torch.testing.assert_close(
        first.values[:, [0, 3, 4, 5]], next_.values[:, [0, 3, 4, 5]], rtol=0, atol=0
    )
    assert not torch.equal(first.values[:, 6, :6], next_.values[:, 6, :6])
    next_.values[:, 2].sum().backward()
    assert plan.grad[:, :4].abs().sum() > 0 and plan.grad[:, 4:].abs().sum() == 0
    cue = torch.randn(3, 24)
    torch.testing.assert_close(
        base(obs, ask, plan, cue=cue), model(obs, ask, plan, cue=cue), atol=0, rtol=0
    )
    missing = torch.zeros(3, dtype=torch.bool)
    torch.testing.assert_close(
        model(obs, ask, plan * float("nan"), present=missing), model(obs, ask)
    )


def test_no_rate_or_masked_channel_keeps_original():
    parent, net = pair("latent")
    ask = [("state", 8)]
    value = torch.randn(2, 3, 6)
    present = torch.tensor([[True, False, True], [True, True, True]])
    channels = torch.ones_like(value, dtype=torch.bool)
    channels[1, 1, 2] = False
    value[~channels] = float("nan")
    obs = {"state": Signal(value, present, channels=channels)}
    p, q = parent(obs, ask), net(obs, ask)
    assert torch.equal(p.values[0], q.values[0])
    assert torch.equal(p.values[1, :, 2], q.values[1, :, 2])
    assert not torch.equal(p.values[1, :, :2], q.values[1, :, :2])
    assert torch.isfinite(q.values).all()
    with pytest.raises(ValueError):
        replace(CFG, response=False, refinement="latent")


def test_mixed_cues_and_plans_remain_independent():
    _, net = pair("latent")
    rows = [
        Query({"touch": Signal(torch.randn(1, 3, 6))}, [("touch", 4)], torch.randn(1, 4, 7)),
        Query({"state": Signal(torch.randn(1, 64, 6))}, [("state", 8)]),
        Query({"state": Signal(torch.randn(1, 3, 2))}, [("state", 8)], cue=torch.randn(1, 24)),
    ]
    for row, out in zip(rows, predict_batch(net, rows), strict=True):
        torch.testing.assert_close(
            out, net(row.history, row.requests, row.plan, cue=row.cue), atol=3e-6, rtol=3e-5
        )


def test_training_collection_and_ablated_gate(tmp_path):
    import json

    from experiments.multimodal.download import digest
    from experiments.multimodal.robot_data import store

    folder = tmp_path / "shear"
    file = folder / "train.npz"
    store(file, **shear.generate(64, 17))
    (folder / "index.json").write_text(
        json.dumps({"train": {"sha256": digest(file), "windows": 128}})
    )
    ds = streams.load("shear", root=tmp_path, verify=False)
    parent, _ = pair("latent")
    old = {k: t.clone() for k, t in parent.state_dict().items()}
    examples, log = refine.collect(parent, ds, 32, 11, 217)
    assert log["predictions"] == 192 and parent.refiner is None
    assert examples.inputs.valid.sum() == 32 * 3 * (3 + 2)
    assert all(torch.equal(t, old[k]) for k, t in parent.state_dict().items())
    assert not examples.inputs.latent.requires_grad
    settings = SimpleNamespace(device="cpu", seed=8, steps=5, batch=4, lr=0.001)
    for variant in ("local", "latent"):
        head, history = refine.fit(vars(CFG), dict(shear=examples), settings, variant)
        assert all(np.isfinite(r["loss"]) for r in history)
        x = examples.inputs
        y = head(x)
        z = head(x._replace(latent=x.latent.roll(1, 0)))
        assert torch.equal(y, z) == (variant == "local")
    assert all(torch.equal(t, old[k]) for k, t in parent.state_dict().items())
    before = Refiner(24, 7, "latent")
    assert sum(p.numel() for p in before.parameters()) > 0
