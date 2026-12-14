"""Timing workloads must compute the outputs whose cost they report."""

import copy

import numpy as np
import pytest
import torch

from experiments.multimodal import latency, latency_report
from fiber.multimodal import Config, FiberJEPA


@torch.inference_mode()
def test_reuse_and_variable_length_observations():
    model = FiberJEPA(
        Config(width=48, heads=2, depth=1, latent=24, motion=True, stereo=True, response=True)
    ).eval()
    cases, ids = latency.inputs(model)
    assert len(ids) == 12 and tuple(cases) == latency.WORK
    x = cases["reuse64"]()
    y = cases["reencode64"]()
    assert x.latent.shape == (1, 64, 1, 24) and y.latent.shape == (64, 1, 24)
    assert latency.equivalent(x, y) <= latency.TOL
    assert len(cases["mixed"]()) == 6
    assert cases["speech"]().shape == (1, 35)
    assert cases["all"]().latent.shape == (1, 8, 24)
    out = latency.calls(cases, torch.device("cpu"), trials=2, warm=0)
    v = out["results"]["motion"]
    assert latency_report.time_row(v, 2, False) == v["ms"]
    altered = copy.deepcopy(v)
    altered["ms"]["median"] += 1
    with pytest.raises(AssertionError):
        latency_report.time_row(altered, 2, False)
    history = latency.histories(model, (8, 19, 64), chunk=17, runs=1)
    assert max(h["max_difference"] for h in history) < latency.TOL


def test_input_values_are_exact_binary_fractions():
    a = latency.levels(np.random.default_rng(123), (5, 6))
    assert torch.equal(a * 16384, (a * 16384).round())
    assert torch.equal(a, latency.levels(np.random.default_rng(123), a.shape))
    with pytest.raises(ValueError, match="Invalid times"):
        latency.moments([0, 1])
