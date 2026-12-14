"""Check the clock and label boundary on the external sensor forecast."""

import numpy as np
import pytest
import torch

from experiments.multimodal import outside, outside_data
from fiber.multimodal import Config, FiberJEPA


def history():
    x = torch.randn(2010, 3, generator=torch.Generator().manual_seed(321))
    x[303:334, 2] = float("nan")
    return x


def test_use_only_early_calibration():
    x = history().numpy()
    changed = x.copy()
    stop = outside_data.bounds(len(x))["prefix"][1]
    changed[stop:] *= 300
    np.testing.assert_equal(
        outside_data.normalize(x)[:stop], outside_data.normalize(changed)[:stop]
    )
    assert outside_data.checksum(x) != outside_data.checksum(changed)
    assert outside_data.checksum(x) != outside_data.checksum(np.nan_to_num(x))


def test_support_matches_an_actual_arrival_stream():
    x = history()
    for first, pairs, q in outside.groups(x, "dev"):
        assert torch.equal(pairs, outside.support(outside.known(x[: first + 1]), first))
        assert len(pairs) <= outside.CAPACITY and (pairs + 8 <= q.min()).all()
        seen = x.clone()
        seen[first + 1 :] = float("nan")
        assert torch.equal(pairs, outside.support(outside.known(seen), first))


def test_no_future_in_key_or_early_decisions():
    x = history()
    model = FiberJEPA(
        Config(width=24, heads=2, depth=1, slots=4, decoder_depth=1, latent=8, response=True)
    ).eval()
    original = outside.evaluate(model, x, "dev", 24, "cpu")
    future = x.clone()
    future[1022:] *= 7
    changed = outside.evaluate(model, future, "dev", 24, "cpu")
    before = original["origin"] < 1022 - 8
    assert before.any() and (~before).any()
    for k in original:
        np.testing.assert_equal(original[k][before], changed[k][before])
    assert not np.array_equal(original["squared"], changed["squared"])
    rows = torch.tensor([1004, 1021])
    with torch.inference_mode():
        for a, b in zip(
            outside.forecast(model, x, rows, "cpu"),
            outside.forecast(model, future, rows, "cpu"),
            strict=True,
        ):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_reject_bad_calendar():
    with pytest.raises(ValueError, match="delay"):
        outside.evaluate(None, history(), "dev", 5, "cpu")
