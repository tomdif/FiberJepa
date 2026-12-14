"""Matched transfer analysis refuses changed training or gallery assignments."""

from copy import deepcopy

import numpy as np
import pytest

from experiments.multimodal import object_report, spoken_report, train
from experiments.multimodal import teaching_lock as lock
from experiments.multimodal import teaching_report as report


def records():
    out = {}
    for key in (*object_report.FITS, *lock.RUNS):
        full = key.startswith("shared")
        d = {
            "owner": np.repeat(np.arange(4), 3),
            "phrase": np.arange(12),
            "shared": np.tile(np.array([False, True, False]), 4),
            "alternate": np.roll(np.arange(12), 3),
        }
        for k, src, _ in spoken_report.TASKS:
            n = 4 if src == "rgb" else 12
            d[k] = np.tile([int(not full), 1, 1], (n, 1))
        out[key] = d
    return out


def test_pairs_keep_galleries_and_transfer_direction():
    data = records()
    a = report.comparisons(data, draws=80)
    assert len(a) == 80
    for name, metrics in a.items():
        assert metrics["missing"] not in (metrics["source"], metrics["target"])
        assert metrics["units"] == 4 and metrics["difference"] == pytest.approx(100)
        assert metrics["n"] == {"images": 4, "recordings": 12, "unseen": 8}[metrics["subset"]]
    data["omit_text_s0"]["predict_audio_to_rgb"][:, 0] = 0
    b = report.comparisons(data, draws=80)
    assert b["predict_audio_to_rgb_recordings_mean"]["difference"] == pytest.approx(200 / 3)
    assert b["predict_audio_to_rgb_recordings_mean"]["ci95"] == pytest.approx([200 / 3] * 2)
    assert b["predict_rgb_to_audio_images_mean"]["difference"] == pytest.approx(100)
    data["omit_text_s0"]["phrase"][0] = 7
    with pytest.raises(ValueError, match="Unmatched"):
        report.comparisons(data, draws=80)


def test_control_schedule():
    source = ["shear"]
    spec = dict(steps=4, lr=0.001, seed=0, probe=2, withheld="text")
    trace = []
    for i, (ds, other) in enumerate(train.order(30017, 4, source)):
        trial = dict(
            source=ds,
            secondary=other,
            step=i + 1,
            lr=train.schedule(i, 4, 0.001),
            rgb_to_audio=0.5,
            audio_to_rgb=0.75,
            old_loss=2.3,
            loss=4.0,
            preclip=0.4,
            cosine=0.1,
            caption_norm=0.5,
            rehearsal_norm=0.1,
        )
        if i != 2:
            trial["relative_update"] = 0.01
        trace.append(trial)
    summary = lock.schedule(trace, spec, source)
    assert summary["steps"] == 4 and summary["conflicts"] == 0
    for change in (
        dict(rgb_to_text=0.2),
        dict(audio_to_rgb=-0.2),
        dict(caption_norm=float("nan")),
        dict(source="cube"),
        dict(step=200),
    ):
        bad = deepcopy(trace)
        bad[-1].update(change)
        with pytest.raises(ValueError):
            lock.schedule(bad, spec, source)
    with pytest.raises(ValueError):
        lock.schedule(trace[:-1], spec, source)
