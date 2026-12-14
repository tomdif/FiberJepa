"""Crossed training and gallery controls must preserve pairing and query roles."""

import numpy as np
import pytest

from experiments.multimodal import aspect_report as report
from experiments.multimodal import audit, spoken_eval
from experiments.multimodal import overlap_lock as lock


def toy():
    raw, pairs = {}, {}
    for run in (*lock.CONTROL, *lock.FINAL, *(f"omit_rgb_s{i}" for i in lock.SEEDS)):
        system = run.startswith("aspect_")
        two = run.startswith("omit_")
        d = dict(
            owner=np.repeat(np.arange(5), 2),
            shared=np.zeros(10, bool),
            phrase=np.arange(10),
            alternate=np.roll(np.arange(10), 2),
        )
        for n, x, y in spoken_eval.tasks():
            count = 5 if x == "rgb" else 10
            # Only the two-view fit and correct mixed inputs always hit.
            # Alternative losses tie two candidates when the key is a forecast.
            d[n] = np.tile([int(not (two or n.startswith("both"))), 1, 1], (count, 1))
            if n.startswith("predict_"):
                d[report.key("reciprocal", n)] = np.tile([int(not system), 2, 1], (count, 1))
        (pairs if two else raw)[run] = d
    return raw, pairs


def test_training_key_and_cue_are_separate():
    raw, ablation = toy()
    out = report.retrieval(raw, ablation, draws=80)
    for item in out.values():
        k = item["kind"]
        treatment = item["first"]
        assert item["units"] == 5
        assert item["n"] == (5 if item["direction"].startswith("rgb_") else 10)
        if k == "training":
            expected = 50 if treatment.startswith("reciprocal") else 0
        elif k == "spelling":
            expected = -50 if treatment.startswith("reciprocal") else -100
        elif k == "fixed_key":
            expected = 50 if treatment.endswith("reciprocal") else 0
        elif k == "key":
            expected = 0 if treatment.startswith("standard") else 50
        elif k == "mixed":
            expected = 50 if treatment.startswith("reciprocal") else 100
        else:
            assert k == "swap"
            expected = 100
        assert item["difference"] == expected
        assert item["ci95"] == [expected] * 2
    raw["aspect_directed_s0"]["predict_audio_to_text"][:, 0] = 0
    v = report.retrieval(raw, ablation, draws=40)
    primary = "training__audio_to_text__directed.universal__standard.universal__mean"
    assert v[primary]["difference"] == pytest.approx(100 / 3)
    ablation["omit_rgb_s42"]["owner"][0] = 1
    with pytest.raises(ValueError, match="Unmatched"):
        report.retrieval(raw, ablation, draws=40)


def test_registration_accepts_only_the_specified_implementation():
    ref = audit.record(lock.freeze.ROOT / "continual.json")["shared12_s42"]["config"]
    spec = dict(
        ref,
        rule="directed",
        loss_code=lock.LOSS,
        trainer=lock.DRIVER,
        device="NVIDIA RTX PRO 6000 Blackwell Server Edition",
    )
    lock.expected(spec, ref, "directed", 42, 26624)
    for change in (
        dict(steps=26623),
        dict(seed=0),
        dict(rule="standard"),
        dict(lr=1e-3),
        dict(loss_code="different"),
    ):
        with pytest.raises(ValueError, match="Mismatched"):
            lock.expected({**spec, **change}, ref, "directed", 42, 26624)
