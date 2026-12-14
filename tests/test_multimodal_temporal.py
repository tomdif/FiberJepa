"""Bounded multiscale temporal evidence, including gaps, cold starts and mixed batches."""

import math

import pytest
import torch

from fiber.multimodal import Config, FiberJEPA, Query, Signal, predict_batch
from fiber.multimodal import temporal as t
from fiber.multimodal.signals import parse


def model(use=True, *, live=True):
    torch.manual_seed(123)
    m = FiberJEPA(
        Config(
            width=48, heads=3, slots=5, depth=2, latent=24, response=True, motion=True, temporal=use
        )
    ).eval()
    if use and live:
        torch.nn.init.normal_(m.encoder.temporal.encode[-1].weight, std=0.1)
    return m


def test_original_initialization_exact_and_residual_learns():
    a, b = model(False), model(live=False)
    for name, p in a.state_dict().items():
        assert torch.equal(p, b.state_dict()[name])
    x = torch.randn(3, 40, 6, requires_grad=True)
    observed = {"state": Signal(x)}
    u = a(observed, [("text", 0), ("state", 8)])
    v = b(observed, [("text", 0), ("state", 8)])
    for left, right in zip(u, v, strict=True):
        assert torch.equal(left, right)
    v.latent[:, 0, 0].sum().backward()
    assert b.encoder.temporal.encode[-1].weight.grad.abs().sum() > 0
    assert torch.isfinite(x.grad).all()
    with pytest.raises(ValueError):
        Config(temporal=1)


def info(signal):
    track = {}
    t.append(track, "state", parse("state", signal))
    return t.statistics(track["state"], *t.frequencies())


def test_harmonic_power_phase_rate_and_masks():
    time = torch.arange(-63, 1, dtype=torch.float32)
    v = torch.sin(time * math.tau / 8)
    x = torch.stack([v, v.roll(3), v * 0])[:, :, None]
    summary, keep = info(Signal(x, times=time))
    assert keep.all()
    power = summary[..., -len(t.BANDS) + 1 :]
    assert power[0, 0].argmax() == t.BANDS.index(8)
    torch.testing.assert_close(power[0], power[1], atol=1e-5, rtol=1e-5)
    assert power[2].abs().sum() == 0
    assert summary[:, 1:].abs().sum() == 0
    z = torch.tensor([[[1.0, 0.0, 0.0], [float("nan"), 5.0, 0.0], [9.0, 1.0, 0.0]]])
    yes = torch.ones_like(z, dtype=torch.bool)
    yes[:, 1, 0] = False
    f, _ = info(Signal(z, times=torch.tensor([-3.0, -1.0, 0.0]), channels=yes))
    assert (f[0, 0, 5:8].abs() < 0.0003).all()
    assert f[0, 1, 5:8].abs().max() > 1
    assert torch.isfinite(f).all()
    f, k = info(Signal(z, times=torch.zeros(3), channels=yes))
    assert not k.any() and not f.any()


def test_streaming_chunk_boundaries_and_storage():
    m = model()
    time = torch.arange(-116, 1, dtype=torch.float32)
    time = time * (1 + time.abs() / 100)
    x = torch.randn(3, len(time), 7)
    seen = torch.rand_like(x) > 0.3
    x[~seen] = torch.nan
    masks = torch.rand(3, len(time)) > 0.3

    def block(i, j):
        s = slice(i, j)
        return {
            "state": Signal(x[:, s], masks[:, s], time[s], seen[:, s]),
            "action": Signal(x[:, s, :2].nan_to_num(), times=time[s]),
        }

    a = m.observe(block(0, None))
    b = m.observe_stream(block(i, j) for i, j in ((0, 5), (5, 70), (70, 79), (79, None)))
    for p, q in zip(a, b, strict=True):
        torch.testing.assert_close(p, q, atol=8e-6, rtol=1e-5)
    hist = {}
    t.append(hist, "state", parse("state", block(0, None)["state"]))
    tail = hist["state"]
    assert (
        tail.size(1) == 64 and tail.untyped_storage().nbytes() == tail.numel() * tail.element_size()
    )
    assert torch.isfinite(tail).all()


def test_mixed_rows_padding_and_cold_starts():
    m = model()
    obs = {"state": Signal(torch.randn(1, 72, 6)), "touch": Signal(torch.randn(1, 9, 4))}
    rows = [
        Query(obs, [("text", 0), ("state", 8)]),
        Query({"state": Signal(torch.randn(1, 3, 4))}, [("state", 4)]),
        Query({"state": Signal(torch.randn(1, 1, 16))}, [("state", 4)]),
        Query({"text": Signal.now(torch.tensor([[9, 4, 1]]))}, [("audio", 0)]),
    ]
    together = predict_batch(m, rows)
    for a, row in zip(together, rows, strict=True):
        b = m(row.history, row.requests)
        for p, q in zip(a, b, strict=True):
            torch.testing.assert_close(p, q, atol=6e-6, rtol=1e-5)
    new = m.observe(obs).slots
    m.encoder.temporal = None
    assert not torch.allclose(new, m.observe(obs).slots)
    torch.testing.assert_close(
        together[2].latent, m(rows[2].history, rows[2].requests).latent, atol=6e-6, rtol=1e-5
    )


def test_missing_stream_inert_temporal_gradients_and_prefix_causality():
    m = model()
    x = torch.randn(3, 64, 6, requires_grad=True)
    mask = torch.rand_like(x) > 0.5
    v = {"state": Signal(x, channels=mask)}
    w = dict(
        v,
        touch=Signal(
            torch.full((3, 40, 4), float("nan")), present=torch.zeros(3, 40, dtype=torch.bool)
        ),
    )
    plan = torch.randn(3, 8, 2, requires_grad=True)
    a = m(w, [("state", 4), ("state", 8)], plan)
    b = m(v, [("state", 4), ("state", 8)], plan)
    torch.testing.assert_close(a.latent, b.latent, atol=5e-6, rtol=1e-5)
    a.latent[:, 0, 0].sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad[mask].abs().sum() > 0
    assert not x.grad[~mask].any() and not plan.grad[:, 4:].any()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in m.encoder.temporal.parameters()
    )
