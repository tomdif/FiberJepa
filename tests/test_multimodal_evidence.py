"""Keep the room, speaker, intervention and participant units of analysis intact."""

import numpy as np
import pytest

from experiments.multimodal import evidence


def test_two_estimands_are_intentionally_different():
    a, b = [1, 1, 1, 0], [0, 0, 0, 1]
    units = [10, 10, 10, 30]
    rows = evidence.compare(a, b, units, scale=100, draws=500)
    assert rows["difference"] == 50 and rows["units"] == 2 and rows["n"] == 4
    assert rows["ci95"] == [-100, 100]
    assert evidence.compare(a, b, units, equal=True, draws=500)["difference"] == 0
    with pytest.raises(ValueError, match="Nonfinite"):
        evidence.compare([np.nan], [0])


def test_voice_index_respects_word_and_door():
    x = dict(
        utterance=np.array([[0, 1], [2, 3]]),
        speaker=np.array([[0, 1], [0, 2]]),
        label=np.array([[0, 1], [1, 0]]),
        cross=np.array([[True, False], [False, True]]),
        voice=np.array([[[1, 0], [1, 0]], [[0, 1], [0, 1]]]),
        other=np.zeros((2, 2, 2), bool),
    )
    a = evidence.compare_voice(x, x, "other")
    assert a["both_crossings_pp"]["difference"] == 100
    assert a["perfect_group_pp"]["difference"] == 0
    assert a["four_decisions_pp"]["difference"] == 50
    assert a["by_speaker_pp"]["units"] == 3
    with pytest.raises(ValueError, match="Unmatched"):
        evidence.compare_voice(x, dict(x, utterance=x["utterance"][::-1]))


def test_intervention_ties_count_half():
    x = dict(
        cluster=np.repeat(np.arange(3), 2),
        cart_truth=np.array([0, 1, 5, 4, 7, 8]),
        all_position=np.array([-1, 0, 0, 0, 0, -1]),
    )
    np.testing.assert_array_equal(evidence.order(x), [1, 0.5, 0])
    with pytest.raises(ValueError, match="intervention"):
        evidence.order(dict(x, cluster=np.arange(6)))


def test_storage_totals_are_reproducible_from_pack_index():
    r = evidence.audit.record(evidence.audit.PAPER / "storage.json")
    assert set(r["datasets"]) == set(evidence.audit.streams.ALL) | {"explore"}
    for mode, total in r["total"].items():
        assert sum(item[mode] for item in r["datasets"].values()) == total
    for name, item in r["datasets"].items():
        assert item["sha256"] == evidence.audit.pack_hash(name, "train")
        assert len(item["batches"]) == len(r["seeds"]) == 3
        assert item["mapped"] <= item["resident"]
