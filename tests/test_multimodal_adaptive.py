"""Sensor-wise interpolation stays inside the shared numeric forecast contract."""

import pytest
import torch

from fiber.multimodal import Config, FiberJEPA, Query, Signal, predict_batch
from fiber.multimodal.training import observe_chunked


def network(readout="adaptive", temporal=False):
    torch.manual_seed(379)
    return FiberJEPA(
        Config(
            width=48,
            depth=1,
            heads=3,
            slots=4,
            latent=24,
            decoder_depth=1,
            motion=True,
            stereo=True,
            response=True,
            refinement=readout,
            temporal=temporal,
        )
    ).eval()


def histories():
    return {
        "state": Signal(torch.randn(2, 91, 6), times=torch.arange(-90, 1)),
        "touch": Signal(torch.randn(2, 6, 3), times=torch.arange(-5, 1)),
        "action": Signal(torch.randn(2, 4, 4), times=torch.arange(-4, 0)),
    }


@pytest.mark.parametrize("temporal", [False, True])
def test_bounded_history_and_gradients(temporal):
    net = network(temporal=temporal)
    ctx = histories()
    v = ctx["state"].values.requires_grad_()
    v.retain_grad()
    original = net.observe(ctx)
    assert original.trace.shape == (2, 3, 64, 33)
    assert torch.equal(original.trace[:, 0, :, :6], v[:, -64:])
    chunks = [
        {"state": Signal(v[:, :19], times=torch.arange(-90, -71))},
        {"state": Signal(v[:, 19:73], times=torch.arange(-71, -17))},
        {**ctx, "state": Signal(v[:, 73:], times=torch.arange(-17, 1))},
    ]
    requests = [("state", 1), ("state", 8), ("touch", 4), ("text", 0), ("action", 1)]
    command = torch.randn(2, 8, 4)
    base = net.predict(original, requests, command)
    for short in (
        net.observe_stream(chunks),
        observe_chunked(net, ctx, {"state": 5, "touch": 1, "action": 2}),
    ):
        assert torch.equal(original.trace, short.trace)
        # The online reader is inference-only. The chunked reader retains autograd.
        with torch.set_grad_enabled(not short.slots.is_inference()):
            result = net.predict(short, requests, command)
        torch.testing.assert_close(result.values, base.values, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(result.latent, base.latent, atol=1e-5, rtol=1e-5)
    result.values.square().mean().backward()
    assert v.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.refiner.parameters())


def test_preserve_embedding_goals_and_missing_history():
    parent = network("latent")
    net = network()
    detail = net.load_state_dict(parent.state_dict(), strict=False)
    assert detail.missing_keys and not detail.unexpected_keys
    assert all(k.startswith(("refiner.blend.", "refiner.statistics.")) for k in detail.missing_keys)
    ctx = histories()
    ctx["touch"] = Signal.now(ctx["touch"].values[:, -1])
    requests = [("state", 8), ("touch", 4), ("action", 4), ("text", 0), ("state", 9)]
    for cue in (None, torch.randn(2, 24)):
        a, b = [m(ctx, requests, cue=cue) for m in (parent, net)]
        assert torch.equal(a.latent, b.latent)
        assert torch.equal(a.values[:, 1:], b.values[:, 1:])
        assert torch.equal(a.values[:, 0], b.values[:, 0]) == (cue is not None)
    # A hidden sample is not a physical measurement and cannot contaminate the prior.
    raw = ctx["state"].values
    observed = torch.rand_like(raw) > 0.2
    observed[:, -1] = True
    outs = [
        net({"state": Signal(raw.masked_fill(~observed, s), channels=observed)}, requests)
        for s in (0.0, float("nan"))
    ]
    assert torch.equal(outs[0].values, outs[1].values)


def test_plan_temporal_boundary_and_mixed_sensors():
    net = network()
    raw = histories()
    ctx = {k: Signal(w.values[:1], times=w.times) for k, w in raw.items()}
    base = torch.randn(1, 8, 4)
    changed = base.clone()
    changed[:, 4:] += 17
    requests = [("state", 4), ("touch", 4), ("action", 1), ("state", 8)]
    a, b = [net(ctx, requests, plan=plan) for plan in (base, changed)]
    assert torch.equal(a.values[:, :3], b.values[:, :3])
    assert not torch.equal(a.values[:, 3:], b.values[:, 3:])
    other = {"state": Signal(torch.randn(1, 4, 3))}
    jobs = [Query(ctx, requests, plan=base), Query(other, [("state", 1), ("state", 4)])]
    out = predict_batch(net, jobs)
    for q, y in zip(jobs, out, strict=True):
        direct = net(q.history, q.requests, q.plan)
        torch.testing.assert_close(y.values, direct.values, atol=2e-5, rtol=1e-5)
