"""A moving forecast origin requires re-stamping media and recomputing boundary rates."""

import numpy as np
import pytest
import torch

from fiber.multimodal import Config, FiberJEPA, RollingContext, Signal, encode_text
from fiber.multimodal.signals import STREAMS


def network(temporal=False):
    torch.manual_seed(119)
    model = FiberJEPA(
        Config(
            width=48,
            heads=3,
            depth=1,
            slots=4,
            latent=24,
            motion=True,
            response=True,
            temporal=temporal,
            stereo=True,
        )
    ).eval()
    if temporal:
        with torch.no_grad():
            for p in model.encoder.temporal.parameters():
                if p.ndim == 2:
                    p.normal_(0, 0.03)
    return model


def event(i):
    def img():
        return torch.randint(256, (2, 64, 64, 3), dtype=torch.uint8)

    valid = torch.tensor([True, i % 3 != 1])
    x = torch.randn(2, 1, 6)
    mask = torch.rand_like(x) > 0.2
    x[~mask] = float("nan")
    row = {"state": Signal(x, channels=mask)}
    if i % 2 == 0:
        row["rgb"] = Signal.now(img(), valid)
        row["action"] = Signal.now(torch.randn(2, 2))
    if i % 3 == 0:
        row["text"] = Signal.now(encode_text(["stay left", "other side"]), valid)
        row["wrist"] = Signal.now(img(), ~valid)
    if i % 4 != 0:
        row["touch"] = Signal.now(torch.randn(2, 6), valid)
        row["audio"] = Signal.now(torch.randint(256, (2, 64, 64, 2), dtype=torch.uint8), valid)
    return row


def dense(events, at, cap, age):
    result = {}
    for k in STREAMS:
        picked = [(t, e[k]) for t, e in events if k in e and at - t <= age][-cap[k] :]
        if not picked:
            continue

        def join(field):
            values = [getattr(row, field) for _, row in picked]
            return torch.cat(values, 1) if values[0] is not None else None

        times = torch.tensor([t - at for t, _ in picked], dtype=torch.float32)
        result[k] = Signal(join("values"), join("present"), times, join("channels"))
    return result


@pytest.mark.parametrize("temporal", [False, True])
def test_dynamic_cache_equals_dense_moving_clock(temporal):
    net = network(temporal)
    caps = {k: 2 + i % 4 for i, k in enumerate(STREAMS)}
    ctx = RollingContext(net, capacity=caps, max_age=6.5)
    events = []
    query = [("rgb", 0), ("touch", 1), ("state", 4), ("text", 8)]
    plans = torch.randn(2, 8, 2)
    at = 1_693_842_031.0
    for i in range(18):
        at += 0.25 if i % 3 == 2 else 1.25
        updates = event(i)
        for k, v in updates.items():
            ctx.push(at, {k: v})
        events.append((at, updates))
        for origin in (at, at + 0.125):
            full = dense(events, origin, caps, ctx.max_age)
            with torch.inference_mode():
                direct = net.observe(full)
                expected = net.predict(direct, query, plans)
                first = ctx.observe(origin)
                actual = ctx.predict(origin, query, plans)
            for x, y in zip((*direct, *expected), (*first, *actual), strict=True):
                torch.testing.assert_close(x, y, atol=5e-6, rtol=5e-6)
            if origin > at:
                assert not first.visible.any()
            assert all(v <= caps[k] for k, v in ctx.counts.items())


def test_evicts_media_does_not_reencode_or_store_caller_views():
    net = network()
    ctx = RollingContext(net, capacity={"rgb": 2, "state": 2}, max_age=8)
    events = []
    hook = net.encoder.sensors.rgb.register_forward_hook(lambda *_: events.append(1))
    try:
        rgb = torch.ones((2, 64, 64, 3), dtype=torch.uint8)
        state = torch.tensor([[1.0, 2.0], [9.0, 5.0]])
        ctx.push(0.0, {"rgb": Signal.now(rgb), "state": Signal.now(state)})
        original = ctx.observe(0.0)
        rgb.fill_(99)
        state.fill_(77.0)
        for x, y in zip(ctx.observe(0.0), original, strict=True):
            assert torch.equal(x, y)
        assert len(events) == 1
        assert not torch.equal(ctx.observe(1).slots, original.slots)
        assert len(events) == 1
        totals = []
        for i in range(2, 16):
            ctx.push(i, {"rgb": Signal.now(rgb), "state": Signal.now(state)})
            ctx.observe(i)
            totals.append(ctx.tensor_bytes)
        assert len(events) == 15 and len(set(totals)) == 1
        assert ctx.counts == dict(rgb=2, state=2)
        with pytest.raises(ValueError, match="remain"):
            ctx.observe(100)
        assert ctx.tensor_bytes == 0
        ctx.reset()
        assert ctx.tensor_bytes == 0
    finally:
        hook.remove()


def test_schema_clock_and_cache_invalidation():
    net = network()
    for invalid in [0, -1, None, False, {}, {"bad": 1}, {"text": 0.5}]:
        with pytest.raises(ValueError):
            RollingContext(net, capacity=invalid, max_age=10)
    for invalid in [-1, True, np.nan, np.inf]:
        with pytest.raises(ValueError):
            RollingContext(net, capacity=1, max_age=invalid)
    ctx = RollingContext(net, capacity={"state": 1, "touch": 3}, max_age=3)
    x = Signal.now(torch.zeros(2, 1))
    ctx.push(0, {"state": x})
    for t, d in [
        (-1, {"state": x}),
        (0, {"state": x}),
        (1, {}),
        (1, {"bad": x}),
        (np.nan, {"touch": x}),
        (2, {"touch": Signal.now(torch.ones(3, 1))}),
        (2, {"touch": Signal(x.values, times=torch.zeros(1))}),
        (2, {"state": x, "touch": Signal.now(torch.full((2, 2), float("nan")))}),
    ]:
        with pytest.raises(ValueError):
            ctx.push(t, d)
    assert ctx.counts == {"state": 1, "touch": 0}
    assert ctx.observe(0.0).visible.any()
    with torch.no_grad():
        net.encoder.sensors.types.add_(0.03)
    with pytest.raises(ValueError, match="changed"):
        ctx.observe(0.0)
    ctx.reset()
    ctx.push(2.0, {"state": x})
    with pytest.raises(ValueError, match="order"):
        ctx.observe(1.0)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="autocast"):
        ctx.observe(3.0)
    with pytest.raises(ValueError, match="eval"):
        RollingContext(net.train(), capacity=1, max_age=3)
