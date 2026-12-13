"""Forecast corrections must be causal, differentiable and local to a rollout."""

import json
from pathlib import Path

import torch

from experiments.paarbench.delta import Delta, history
from experiments.paarbench.delta_guard import constrain
from experiments.paarbench.features import SETTINGS


def test_delta_is_identity_at_initialization_and_conditioned_only_on_the_past():
    torch.manual_seed(413)
    net = Delta().eval().requires_grad_(False)
    assert sum(p.numel() for p in net.parameters()) == 496386
    x, z, y = torch.randn(3, 3, 5, 384)
    start = torch.randn(3, 1, 4) * 100
    pv = torch.randn(3, 5, 4) * 75
    act = torch.randn(3, 5, 5, 2).requires_grad_()
    h = history(start, pv, act)
    assert h.shape == (3, 5, 20)
    assert torch.equal(net(x, z, y, h), y)
    net.net[-1].weight.normal_(std=0.04)
    output = net(x, z, y, h)
    args = (x[:1, :3], z[:1, :3], y[:1, :3], history(start[:1], pv[:1, :3], act[:1, :3]))
    torch.testing.assert_close(net(*args), output[:1, :3])
    result = constrain("half", None, y, output)
    assert torch.equal(result, (y + output) * 0.5)
    (grad,) = torch.autograd.grad(result[0, 2].norm(), (act,))
    assert grad.isfinite().all()
    assert grad[0, 2].abs().max() > 0
    assert not grad[0, 3:].any() and not grad[1:].any()


def test_delta_calibration_matches_published_checkpoints():
    root = Path("benchmarks/paarbench/calibration")

    def manifest(tag):
        return json.loads(Path(f"benchmarks/artifacts/paar-{tag}.json").read_text())["files"]

    for task, hits in zip(SETTINGS, [(112, 105, 116), (80, 87, 91)], strict=True):
        fit, raw, guards = (
            json.loads((root / f"{task}-delta{k}.json").read_text())
            for k in ("", "-probe", "-guard")
        )
        assert fit["source"] == raw["checkpoint"] == guards["checkpoint"]
        assert fit["encoder"] == raw["encoder"] == guards["encoder"]
        code = fit["encoder"][:16]
        assert (
            fit["weight_sha256"]
            == manifest("deltas")[f"models/paar-delta/delta_{code}.pt"]["sha256"]
        )
        assert fit["chart"] == manifest("charts")[f"models/paar-charts/chart_{code}.pt"]["sha256"]
        assert fit["training"] * 15 == fit["intervals"] == 109095 and fit["validation"] == 824
        assert min(fit["validation_curve"], key=lambda r: r["criterion"])["epoch"] == fit["epoch"]
        check = guards["half"]
        assert check["validation"]["mse"][-1] < fit["chart_reference"]["mse"][-1]
        assert tuple(d["within20"] for d in (raw["chart"], raw["delta"], check["probe"])) == hits
        assert all(g["probe"]["within20"] < hits[2] for g in (guards["retain"], guards["tangent"]))
