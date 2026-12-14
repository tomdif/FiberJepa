"""A mixed batch must act like separate calls, including its gradients."""

from dataclasses import replace

import pytest
import torch

from fiber.multimodal import Config, FiberJEPA, Query, Signal, encode_text, predict_batch


def fixture(coordinates="fiber"):
    torch.manual_seed(5503)
    model = FiberJEPA(
        Config(
            width=64,
            heads=2,
            depth=2,
            slots=5,
            latent=24,
            motion=True,
            stereo=True,
            response=True,
            coordinates=coordinates,
        )
    ).eval()
    mic = torch.randint(256, (1, 2, 64, 64, 2), dtype=torch.uint8)

    def camera():
        return Signal.now(torch.randint(256, (1, 64, 64, 3), dtype=torch.uint8))

    x = torch.randn(1, 3, 4)
    x[:, 0, 1] = float("nan")
    mask = x.isfinite()
    rows = [
        Query({"state": Signal(torch.randn(1, 64, 6))}, [("text", 0), ("state", 8)]),
        Query({"audio": Signal.now(mic[:, 0, :, :, 0])}, [("text", 0)]),
        Query(
            {
                "wrist": camera(),
                "state": Signal(x, channels=mask, times=torch.tensor([-5.0, -0.5, 0.0])),
                "audio": Signal(mic, torch.tensor([[False, True]]), torch.tensor([-2, 0])),
            },
            [("audio", 8), ("state", 8), ("audio", 8)],
        ),
        Query(
            {
                "rgb": camera(),
                "wrist": camera(),
                "action": Signal(torch.randn(1, 2, 8), times=torch.tensor([-2, -1])),
                "state": Signal.now(torch.randn(1, 8)),
                "touch": Signal(torch.randn(1, 3, 6)),
            },
            [("touch", 4), ("state", 1), ("rgb", 8)],
            torch.randn(1, 8, 8),
        ),
        Query(
            {"state": Signal.now(torch.randn(1, 3))},
            [("state", 1)],
            torch.tensor([[[1.0, float("nan")]]]),
            torch.tensor([[True, False]]),
        ),
        Query(
            {"text": Signal.now(encode_text(["izquierda"], max_bytes=12))},
            [("state", 4), ("action", 4)],
            cue=torch.randn(1, 24),
        ),
    ]
    return model, rows


@pytest.mark.parametrize("mode", ["fiber", "raw", "raw_area", "cosine"])
def test_matches_single_invocations_and_repeats(mode):
    m, rows = fixture(mode)
    calls = []
    hook = m.encoder.register_forward_hook(lambda *_: calls.append(True))
    pred = predict_batch(m, rows)
    assert calls == [True]
    hook.remove()
    for row, expected in zip(rows, pred, strict=True):
        direct = m(row.history, row.requests, row.plan, channels=row.channels, cue=row.cue)
        torch.testing.assert_close(direct, expected, rtol=3e-5, atol=3e-6)
    for a, b in zip(pred, reversed(predict_batch(m, rows[::-1])), strict=True):
        torch.testing.assert_close(a, b, rtol=3e-5, atol=3e-6)


def test_gradients_cannot_cross_records_or_horizons():
    net, rows = fixture()
    u = rows[3].plan.requires_grad_()
    x = rows[0].history["state"].values.requires_grad_()
    y = rows[-1].cue.requires_grad_()
    z = predict_batch(net, rows)
    z[3].values[:, :1].square().mean().backward()
    assert u.grad[:, :4].abs().sum() > 0
    assert u.grad[:, 4:].abs().sum() == 0
    assert x.grad.abs().sum() == y.grad.abs().sum() == 0


def test_require_each_plan_to_cover_the_rows_own_queries():
    model, rows = fixture()
    with pytest.raises(ValueError, match="own requests"):
        predict_batch(model, [*rows, replace(rows[4], requests=[("state", 2)])])
    with pytest.raises(ValueError, match="actuator"):
        predict_batch(model, [replace(rows[4], plan=None)])
    with pytest.raises(ValueError, match="Invalid cue"):
        predict_batch(model, [replace(rows[0], cue=torch.randn(2, 24))])
    with pytest.raises(ValueError, match="size one"):
        predict_batch(model, [Query({"state": Signal.now(torch.randn(2, 6))}, [("state", 8)])])
    with pytest.raises(ValueError, match="Empty"):
        predict_batch(model, [])
    with pytest.raises(ValueError, match="needs a known"):
        predict_batch(model, [Query({}, [("state", 4)])])


def test_observed_nan_and_future_reading_are_still_rejected():
    model, rows = fixture()
    state = rows[0].history["state"]
    with pytest.raises(ValueError, match="Future"):
        predict_batch(
            model,
            [*rows, replace(rows[0], history={"state": replace(state, times=torch.arange(64))})],
        )
    state.values[:, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        predict_batch(model, rows)
