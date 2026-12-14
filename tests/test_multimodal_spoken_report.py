"""Independent audit of caption memberships, ranking arithmetic and paired samples."""

import math

import numpy as np
import pytest

from experiments.multimodal import spoken_eval as ev
from experiments.multimodal import spoken_keys
from experiments.multimodal import spoken_report as report


def gallery():
    owner = np.repeat(np.arange(12), np.arange(12) % 3 + 1)
    phrase = np.arange(len(owner))
    phrase[-1] = 0
    d = dict(
        owner=owner, phrase=phrase, shared=(phrase == 0), alternate=ev.replacement(owner, phrase)
    )
    for key, x, y in report.TASKS:
        rows, targets, labels = ev.labels(d, x, y)
        total = np.bincount(labels[targets])[labels[rows]]
        d[key] = np.stack(
            [np.zeros(len(rows), int), np.full(len(rows), len(targets)), total], axis=1
        )
    return d


def test_uniform_permutation_and_image_weights():
    d = gallery()
    spec = dict(images=12, recordings=24, unique_text=23, text_in_training=2)
    report.grouping(d, spec)
    assert len(spoken_keys.identity(d)) == 3
    rows = report.rows_for("a", "dev", d)
    assert len(rows) == 55
    for r in rows:
        for k in ev.K:
            assert r["r" + str(k)] == r["uniform_r" + str(k)]
        if r["task"] == "both_to_rgb":
            assert r["r1"] == pytest.approx(1 / 12)
        if r["task"] == "predict_rgb_to_text":
            assert (r["photos"], r["queries"], r["candidates"]) == (12, 12, 24)
            assert r["r1"] == pytest.approx(1 / 12)
    for m in (1, 3, 5, 10):
        cut = report.chance(12, np.array([m]))
        assert cut.shape == (1, 3)
        for j, k in enumerate(ev.K):
            assert cut[0, j] == pytest.approx(1 - math.comb(12 - m, k) / math.comb(12, k))
    common = d["shared"].copy()
    common[3] = True
    common[-1] = False
    with pytest.raises(ValueError, match="overlap"):
        report.grouping(dict(d, shared=common), spec)
    with pytest.raises(ValueError, match="keys"):
        report.grouping(dict(d, shared=common.astype(int)), spec)


def test_infeasible_ranks_and_missing_tied_duplicates():
    d = gallery()
    key = "predict_audio_to_text"
    report.possible(d, key, "audio", "text")
    d[key][0] = [0, 1, 1]
    with pytest.raises(ValueError, match="tie"):
        report.possible(d, key, "audio", "text")
    for vector in [[0, 3, 3], [23, 1, 2], [0, 25, 2], [-1, 2, 2], [1, 1, 0]]:
        d[key][0] = vector
        with pytest.raises(ValueError, match="Impossible"):
            report.possible(d, key, "audio", "text")


def test_paired_differences_do_not_mix_photos_and_recordings():
    first, other = gallery(), gallery()
    first["predict_audio_to_rgb"][:] = [0, 1, 1]
    paired = report.compare(first, other, draws=150)
    k = "predict_audio_to_rgb"
    for group, count in (("recordings", 24), ("new", 22)):
        delta = paired[group][k]
        assert delta["difference"] == pytest.approx(100 * 11 / 12)
        assert delta["ci95"] == pytest.approx([100 * 11 / 12] * 2)
        assert delta["n"] == count and delta["units"] == (12 if group == "recordings" else 11)
        assert delta["higher"] == delta["units"]
    assert "predict_rgb_to_audio" in paired["photos"] and k not in paired["photos"]
    inputs = report.compare(first, draws=150)["recordings"]
    assert inputs["both_vs_predict_audio_to_rgb"]["difference"] == pytest.approx(-100 * 11 / 12)
    assert "both_vs_predict_rgb_to_audio" not in inputs
    other["owner"][1] += 1
    with pytest.raises(ValueError, match="Unmatched"):
        report.compare(first, other, draws=150)


def test_variation_requires_complete_repeats():
    source = gallery()
    rows = []
    for name in report.ALL:
        rows.extend(report.rows_for(name, "dev", source))
    seeds = report.variation(rows)
    assert len(seeds) == 55
    assert all(r["minimum"] == r["maximum"] for r in seeds)
    with pytest.raises(ValueError, match="Missing repeat"):
        report.variation([r for r in rows if r["name"] != report.LEAD])
