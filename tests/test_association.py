"""Crossed photo questions must reuse the same options without revealing the match."""

import numpy as np
import pytest
import torch

from experiments.multimodal import association_eval as ev
from experiments.multimodal import association_report, spoken, spoken_data
from fiber.multimodal import Bundle, Config, FiberJEPA, Signal
from fiberjepa import Predictor
from fiberjepa.association import associate


def fixture():
    rng = np.random.default_rng(14)
    owner = np.repeat(np.arange(8), 6)
    text = spoken_data.encode(
        [
            ("a bird flying towards the grass. " * 4 if j % 7 == 0 else "a bird ") + str(j)
            for j in range(len(owner))
        ]
    )
    text[2] = text[0]
    ds = spoken.Corpus(
        "dev",
        owner,
        spoken.labels(text),
        np.zeros(len(owner), bool),
        rng.integers(256, size=(8, 80, 80, 3), dtype=np.uint8),
        text,
        rng.integers(256, size=(48, 4, 64, 64), dtype=np.uint8),
    )
    torch.manual_seed(941)
    net = FiberJEPA(Config(width=48, heads=3, depth=1, slots=4, latent=24, stereo=True)).eval()
    return Predictor(Bundle(net, {}, {})), ds


def test_pairing_limits_and_scores():
    model, ds = fixture()
    d = ev.evaluate(model.model, ds, "cpu")
    groups = d["rows"]
    assert groups.shape == (4, 5, 2)
    assert all(len(np.unique(ds.phrase[pair])) == 10 for pair in groups)
    owner = ds.owner[groups]
    assert len(set(owner[:, 0].ravel())) == 8
    assert (owner[:, :1] == owner).all()
    for target in ev.TARGETS:
        summary = association_report.evaluate(d, target, draws=10)
        assert summary["queries"] == 40 and summary["picture_pairs"] == 4
        values = d[target]
        assert values.shape == (40, len(ev.METHODS), 3)
        for key, limit in (("image", 0.2), ("options", 0.5)):
            assert ev.spoken_eval.hits(values[:, ev.METHODS.index(key)])[:, 0].mean() <= limit
        for name in ev.SELECT:
            scores = d[target + "_scores"]
            choice = (
                scores[:, :2].mean(1) if name == "reciprocal" else scores[:, ev.SELECT.index(name)]
            )
            top = choice.argmax(1)
            for i, row in enumerate(values):
                expected = ev.METHODS.index("given" if i % 2 == top[i] else "wrong")
                np.testing.assert_array_equal(row[ev.METHODS.index(name)], row[expected])


def test_swap_alternatives_and_detect_ties():
    model, ds = fixture()
    ids = ev.layout(ds.owner, ds.phrase).reshape(-1, 2)
    anchor = ds.signal("rgb", ids[:, 0], "cpu")
    options = [ds.signal("audio", j, "cpu") for j in ids.T]
    a = associate(model, "rgb", anchor, "audio", options)
    b = associate(model, "rgb", anchor, "audio", options[::-1])
    torch.testing.assert_close(a.reciprocal, b.reciprocal.flip(1))
    assert (a.index + b.index == 1).all()
    ties = associate(model, "rgb", anchor, "audio", options[:1] * 2)
    assert (ties.index == -1).all()
    invalid = Signal(
        anchor.values, torch.zeros_like(anchor.values[:, :, 0, 0, 0], dtype=torch.bool)
    )
    with pytest.raises(ValueError, match="supply"):
        associate(model, "rgb", invalid, "audio", options)
    with pytest.raises(ValueError, match="different"):
        associate(model, "rgb", anchor, "rgb", options)


def test_invalid_pairing_and_compact_sequence():
    with pytest.raises(ValueError, match="Too few"):
        ev.layout(np.arange(3), np.arange(3))
    a = Signal(torch.tensor([[[0], [7]], [[1], [2]]]), torch.tensor([[False, True], [True, True]]))
    b = Signal(torch.tensor([[[4], [5]], [[0], [9]]]), torch.tensor([[True, True], [False, True]]))
    pair = ev.concatenate(a, b)
    assert pair.values[:, :, 0].tolist() == [[0, 7, 4, 5], [0, 1, 2, 9]]
    assert pair.present.tolist() == [[False, True, True, True]] * 2
