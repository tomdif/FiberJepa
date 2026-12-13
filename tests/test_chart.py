"""Offline splitting, per-row gradients and consistency of visual corrections."""

import json
from pathlib import Path

import numpy as np
import torch

from experiments.paarbench.calibration import basis, fit
from experiments.paarbench.charts import Chart
from experiments.paarbench.features import SETTINGS, rows


def test_draw_uses_only_complete_windows_with_episode_wise_labels():
    lengths = np.arange(27, 727)
    train, starts = rows(lengths)
    assert train.sum() == 630
    assert starts.shape == (700, 2)
    assert (starts >= 0).all() and (starts + 25 < lengths[:, None]).all()
    assert (starts[:, 1] > starts[:, 0]).all()
    assert np.array_equal(starts, rows(lengths)[1])


def test_readout_and_correction_are_row_local():
    torch.manual_seed(12909)
    model = Chart().requires_grad_(False)
    assert sum(p.numel() for p in model.parameters()) == 371716
    x = torch.randn(3, 5, 384, requires_grad=True)
    p = 150 * model.decode(x) + 256
    torch.testing.assert_close(model(x, p), x, atol=1.0e-6, rtol=1.0e-5)
    point = torch.full((3, 5, 2), 200.0, requires_grad=True)
    y = model(x, point)
    torch.testing.assert_close(model(x[:1], point[:1]), y[:1])
    for grad in torch.autograd.grad(y[0].square().sum(), (x, point)):
        assert torch.isfinite(grad).all() and grad[0].abs().max() > 0
        assert torch.count_nonzero(grad[1:]) == 0


def test_basis_and_ridge_recover_an_affine_projection_of_positions():
    q = torch.linspace(17, 496, 60).reshape(2, 15, 2)
    q[..., 1] = q[..., 1].roll(3, -1)
    for w in [2, 5, 9, 14]:
        assert basis(q, w).shape == (2, 15, w)
    x = basis(q, 2)
    weights = torch.tensor([[0.7, -0.4], [0.12, 0.64]])
    torch.testing.assert_close(fit(x, x @ weights, 1.0e-8), weights)


def test_training_diagnostics_are_for_the_correct_encoder_and_window():
    root = Path("benchmarks/paarbench/calibration")
    weights = json.loads(Path("benchmarks/artifacts/paar-charts.json").read_text())["files"]
    for name, count in zip(SETTINGS, [(87, 112), (66, 80)], strict=True):
        linear, chart, plan = (
            json.loads((root / f"{name}-{k}.json").read_text()) for k in ("linear", "chart", "plan")
        )
        assert linear["network"] == chart["source"] == plan["checkpoint"]
        assert chart["train"] == 7273 and chart["validation"] == 824
        assert chart["baseline"] == linear["bridge"]
        assert len(chart["curves"]) == 21 and len(linear["variants"]) == 12
        assert f"models/paar-charts/chart_{chart['encoder'][:16]}.pt" in weights
        selected = next(v for v in chart["curves"] if v["penalty"] == 0.4 and v["epoch"] == 20)
        assert sum(selected["corrected"]) < sum(chart["baseline"])
        assert (
            tuple(
                v["within20"]
                for v in plan["results"]
                if v["mix"] == 0.8 and v["penalty"] in (None, 0.4) and v["strength"] != 0.5
            )
            == count
        )
