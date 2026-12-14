"""Tied candidates, repeated observations and withheld modalities in full-gallery retrieval."""

import math

import numpy as np
import pytest
import torch

from experiments.multimodal import spoken, spoken_data
from experiments.multimodal import spoken_eval as ev
from fiber.multimodal import Config, FiberJEPA


def test_expected_credit_matches_exact_combinatorial_probability():
    ranks = []
    expected = []
    for larger in range(13):
        for ties in range(1, 14):
            for valid in range(1, ties + 1):
                ranks.append([larger, ties, valid])
                cuts = (min(max(0, k - larger), ties) for k in ev.K)
                expected.append([1 - math.comb(ties - valid, z) / math.comb(ties, z) for z in cuts])
    np.testing.assert_allclose(ev.hits(np.asarray(ranks)), expected, atol=2e-15)
    with pytest.raises(ValueError):
        ev.hits(np.array([[0, 2, 3]]))


def test_grouped_retrieval_never_uses_row_position_as_tie_breaker():
    x = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, -1.0]])
    rows = np.array([1, 0])
    gallery = np.array([0, 1, 1, 3, 1])
    for block in (1, 2, 128):
        for k in range(len(gallery)):
            r = ev.gallery(x, y.roll(k, 0), rows, np.roll(gallery, k), block)
            np.testing.assert_array_equal(r, [[0, 3, 2], [0, 1, 1]])
            np.testing.assert_allclose(ev.hits(r)[:, 0], [2 / 3, 1])
    with pytest.raises(ValueError, match="No correct"):
        ev.gallery(x, y, rows + 55, gallery, 2)


def test_all_six_directions_and_mixed_sensor_swaps():
    rng = np.random.default_rng(52)
    n = 16
    owner = np.repeat(np.arange(n), 2)
    text = spoken_data.encode([f"blue building {k}" for k in range(n * 2)])
    text[2] = text[0]
    shared = np.zeros(len(owner), bool)
    shared[0] = shared[2] = True
    ds = spoken.Corpus(
        "dev",
        owner,
        spoken.labels(text),
        shared,
        rng.integers(0, 256, (n, 80, 80, 3), dtype=np.uint8),
        text,
        rng.integers(0, 256, (n * 2, 4, 64, 64), dtype=np.uint8),
    )
    alt = ev.replacement(owner, ds.phrase)
    assert (owner[alt] != owner).all() and (ds.phrase[alt] != ds.phrase).all()
    model = FiberJEPA(Config(width=48, heads=3, depth=1, slots=4, latent=24, stereo=True)).eval()
    record = ev.evaluate(model, ds, "cpu", 15, 7)
    full = ev.report(record)
    assert len(full) == 21
    assert full["direct_rgb_to_text"]["queries"] == n
    assert full["predict_audio_to_rgb"]["gallery"] == n
    assert full["predict_text_to_audio"]["gallery"] == n * 2
    assert full["both_to_rgb"]["new_queries"] == n * 2 - 2
    assert full["both_to_audio"]["queries"] == n * 2
    assert "new_queries" not in full["predict_rgb_to_audio"]
    record["alternate"] = np.arange(n * 2)
    with pytest.raises(ValueError, match="Bad swap"):
        ev.report(record)
