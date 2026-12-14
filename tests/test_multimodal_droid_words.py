"""No text enters a scene. Repeated captions and same-scene comparisons keep all positives."""

import numpy as np
import pytest
import torch

from experiments.multimodal import droid_intent as di
from experiments.multimodal import droid_report as dr
from experiments.multimodal import droid_words as dw
from fiber.multimodal import Config, FiberJEPA


def gallery():
    rows = [(i, ("studio", i // 3), [f"open item {i}"], True) for i in range(12)]
    rows[0] = (0, ("studio", 0), ["open item 0", "slide door"], True)
    rows[1] = (1, ("studio", 0), ["slide door"], True)
    rows[11] = (11, ("studio", 3), [], False)
    data, summary = dw.design(rows, [rows[0]], {"word"}, {"word", "open item 2"})
    assert summary["multiple_videos"] == 1
    assert summary["earlier_text"] == 1 and summary["earlier_labels"] == 0
    assert summary["missing_unsuccessful"] == 1 and summary["new_annotated"] == 8
    assert summary["links"] == 12 and summary["sentences"] == 11
    assert np.array_equal(data["seen_scene"], np.arange(12) < 3)
    assert dw.identity(data) == summary["keys"]
    return data


def test_counts_and_repeated_annotated_positives():
    assert dw.normalize(" Pick up...   THE red 1! ") == "pick up the red 1"
    d = gallery()
    before = dw.identity(d)
    d["seen_scene"][2] = False
    assert dw.identity(d) != before
    y = d["links"][:11]
    np.testing.assert_allclose(dr.hits(y.astype(float), y), 1)
    np.testing.assert_allclose(dr.hits(y.T.astype(float), y.T), 1)
    with pytest.raises(ValueError):
        dr.hits(d["links"].astype(float), d["links"])
    blank = dr.hits(np.zeros_like(y, dtype=float), y)
    assert blank[0, 0] == pytest.approx(2 / 11)
    assert blank[1, 1] == pytest.approx(5 / 11)


def test_scene_pairs_do_not_compare_two_valid_answers():
    d = gallery()
    d["full"] = d["links"].astype(float)
    index, right = dr.matched(d, "full")
    assert (right == 1).all() and len(index) == 9
    assert (index == 0).sum() == 2
    d["full"] *= 0
    assert (dr.matched(d, "full")[1] == 0.5).all()
    d["full"] = -d["links"].astype(float)
    assert (dr.matched(d, "full")[1] == 0).all()


def inputs(n):
    rng = torch.Generator().manual_seed(68)
    return dict(
        rgb=torch.randint(256, (n, 48, 64, 64, 3), dtype=torch.uint8, generator=rng),
        wrist=torch.randint(256, (n, 48, 64, 64, 3), dtype=torch.uint8, generator=rng),
        state=torch.randn(n, 48, 10, generator=rng),
    )


def test_chronological_inputs_hide_all_metadata():
    data = inputs(2)
    normal = di.context(data, "full")
    reverse = di.context(data, "reverse")
    repeat = di.context(data, "repeat")
    assert normal.keys() == {"state", "rgb", "wrist"}
    assert di.context(data, "pose").keys() == {"state"}
    assert di.context(data, "primary").keys() == {"rgb"}
    assert di.context(data, "still")["rgb"].values.shape[1] == 1
    for k, v in normal.items():
        assert len(v.times) == (48 if k == "state" else 8)
        assert (v.times.diff() > 0).all() and (v.times[0], v.times[-1]) == (-47, 0)
        assert torch.equal(v.values.flip(1), reverse[k].values)
        assert torch.equal(v.values[:, -1:].expand_as(v.values), repeat[k].values)
        assert torch.equal(v.times, reverse[k].times) and torch.equal(v.times, repeat[k].times)


def test_joint_evaluation_and_paired_bootstrap():
    d = gallery()
    data = inputs(12)
    torch.manual_seed(713)
    m = FiberJEPA(
        Config(width=48, heads=3, slots=4, latent=24, depth=1, motion=True, response=True)
    ).eval()
    scores = di.predict(m, data, d["text"], "cpu")
    assert all(np.isfinite(x).all() and x.shape == (12, 11) for x in scores.values())
    rows, measures = dr.evaluate("probe", {**d, **scores})
    assert len(rows) == 34
    x = dr.intervals(measures, measures, draws=30)
    assert x["all"]["full_r1"]["ci95"] == [0.0, 0.0]
    assert x["all"]["full_r1"]["units"] == 4
    assert x["same_scene"]["full_r1"]["units"] == 4
    assert x["text_all"]["from_text_r1"]["units"] == 11
    assert dr.intervals(measures, draws=30)["unseen_scene"]["full_vs_reverse_r10"]["units"] == 3
