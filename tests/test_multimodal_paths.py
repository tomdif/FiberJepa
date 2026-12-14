"""Observation order, clock normalization, insertion, streaming and deployment parity."""

import pytest
import torch

from fiber.multimodal import Config, FiberJEPA, Query, RollingContext, Signal, predict_batch
from fiber.multimodal.paths import features, join, summarize


def network(mode="area", *, live=True):
    torch.manual_seed(894)
    model = FiberJEPA(
        Config(
            width=48,
            heads=3,
            slots=5,
            depth=1,
            latent=24,
            temporal=True,
            motion=True,
            stereo=True,
            response=True,
            paths=mode,
        )
    ).eval()
    if live and model.encoder.paths is not None:
        torch.nn.init.normal_(model.encoder.paths.read[-1].weight, std=0.04)
    return model


def test_square_orientation_translation_and_clock():
    a = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]])
    x = torch.stack((a, a.flip(0), a + 7, a * 0 + 3))
    times = torch.arange(-4, 1).expand(4, -1)
    valid = torch.ones_like(times, dtype=torch.bool)
    path = summarize(x, times, valid)
    assert path.area[:, -1].tolist() == [1, -1, 1, 0]
    assert not features(path, ordered=False).any()
    v = features(path, ordered=True)
    assert not v[-1].any()
    torch.testing.assert_close(v[0], v[2])
    torch.testing.assert_close(v, features(summarize(x, times * 11 - 17, valid), ordered=True))
    assert not torch.equal(v[0], v[1])


def test_masked_gaps_skip_points_and_bad_payloads():
    x = torch.tensor([[[0.0, 0.0], [float("nan"), 7.0], [1.0, 0.0], [0.0, 1.0]]]).expand(3, -1, -1)
    valid = torch.tensor([[True, False, True, True], [False] * 4, [False, False, True, False]])
    t = torch.tensor([[-4.0, float("nan"), -2.0, 0.0]]).expand(3, -1)
    p = summarize(x, t, valid)
    assert p.seen.tolist() == [True, False, True]
    assert p.area[:, -1].tolist() == [0.5, 0.0, 0.0]
    f = features(p, ordered=True)
    assert not f[1:].any() and torch.isfinite(f).all()
    a, b = summarize(x[:, :1], t[:, :1], valid[:, :1]), summarize(x[:, 1:], t[:, 1:], valid[:, 1:])
    for i, j in zip(p, join(a, b), strict=True):
        torch.testing.assert_close(i, j)


def test_arbitrary_partitions_bounded_storage():
    torch.manual_seed(48)
    x = torch.randn(64, 125, 8).tanh()
    times = (torch.rand(64, 125).cumsum(1) - 125.0) / 64
    valid = torch.rand(64, 125) > torch.linspace(0.0, 1.0, 64)[:, None]
    valid[:, 12:50] = False
    full = summarize(x, times, valid)
    p = None
    start = 0
    for end in (1, 8, 12, 36, 50, 51, 120, 125):
        s = slice(start, end)
        part = summarize(x[:, s], times[:, s], valid[:, s])
        p = part if p is None else join(p, part)
        for m in p:
            assert m.untyped_storage().nbytes() == m.numel() * m.element_size()
        start = end
    for a, b in zip(p, full, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def sample():
    return {
        "state": Signal(torch.randn(2, 6, 5), channels=torch.rand(2, 6, 5) > 0.2),
        "rgb": Signal(torch.randint(256, (2, 6, 64, 64, 3), dtype=torch.uint8)),
        "audio": Signal(
            torch.randint(256, (2, 6, 64, 64, 2), dtype=torch.uint8), torch.rand(2, 6) > 0.3
        ),
        "text": Signal(torch.randint(1, 256, (2, 6, 8))),
    }


@pytest.mark.parametrize("mode", ["area", "endpoints"])
def test_original_initialization_and_backward(mode):
    base, m = network("none"), network(mode, live=False)
    for name, p in base.state_dict().items():
        assert torch.equal(p, m.state_dict()[name])
    s = sample()
    request = [("text", 0), ("state", 8)]
    a, b = base(s, request), m(s, request)
    for left, right in zip(a, b, strict=True):
        assert torch.equal(left, right)
    b.latent[:, 0, 0].sum().backward()
    assert m.encoder.paths.read[-1].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        Config(paths="other")


def test_irregular_chunks_and_moving_forecast_origin():
    m = network()
    s = sample()
    times = torch.tensor([-9.0, -8.0, -5.0, -4.0, -2.0, 0.0])

    def piece(i, j, stamped=True):
        return {
            k: Signal(
                v.values[:, i:j],
                v.present[:, i:j] if v.present is not None else None,
                times[i:j] if stamped else None,
                v.channels[:, i:j] if v.channels is not None else None,
            )
            for k, v in s.items()
        }

    with torch.inference_mode():
        out = m.observe(piece(0, 6))
        stream = m.observe_stream(piece(i, j) for i, j in [(0, 1), (1, 4), (4, 5), (5, 6)])
        moving = RollingContext(m, capacity=6, max_age=12)
        for i, t in enumerate(times):
            moving.push(float(t + 10), piece(i, i + 1, False))
        for other in [stream, moving.observe(10.0)]:
            for a, b in zip(out, other, strict=True):
                torch.testing.assert_close(a, b, atol=8e-6, rtol=1e-5)
        m.encoder.paths = None
        assert not torch.allclose(out.slots, m.observe(piece(0, 6)).slots)


def test_backward_multi_sensor_and_causal_prefix():
    m = network()
    s = sample()
    x = s["state"].values.requires_grad_(True)
    plan = torch.randn(2, 8, 2, requires_grad=True)
    f = m(s, [("audio", 0), ("rgb", 4), ("touch", 8)], plan)
    f.latent[:, 1, 1].sum().backward()
    assert not x.grad[~s["state"].channels].any()
    assert x.grad.abs().sum() > 0 and not plan.grad[:, 4:].any()
    for p in m.encoder.paths.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_mixed_rows_do_not_invent_motion():
    m = network()
    rows = [
        Query(
            {"rgb": Signal.now(torch.randint(256, (1, 64, 64, 3), dtype=torch.uint8))},
            [("audio", 0)],
        ),
        Query({"state": Signal(torch.randn(1, 4, 3))}, [("state", 4), ("text", 0)]),
        Query(
            {
                "rgb": Signal(torch.randint(256, (1, 4, 64, 64, 3), dtype=torch.uint8)),
                "state": Signal(torch.randn(1, 1, 3)),
            },
            [("wrist", 8)],
        ),
    ]
    for row, result in zip(rows, predict_batch(m, rows), strict=True):
        for a, b in zip(result, m(row.history, row.requests), strict=True):
            torch.testing.assert_close(a, b, atol=8e-6, rtol=1e-5)
