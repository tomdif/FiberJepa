"""Check which comparisons count as the three primary outcomes."""

from copy import deepcopy

import pytest

from experiments.multimodal import integration_report as study


def test_slot_policy_and_starts():
    assert set(study.REACH) == set(study.PANEL)
    assert study.REACH[study.ALT] == (False, ("direct", "slots"))
    assert study.REACH[study.PARENT][0] is False
    assert set(study.LANGUAGE) == set(study.PANEL) | {"integrated_s0"}
    assert all("direct" in methods for _, methods in study.REACH.values())
    assert sum(len(m) for _, m in study.REACH.values()) == 14
    primary = study.LEAD + "_direct"
    other = study.ALT + "_direct"
    pair = "vs_" + other + "_by_50"
    info = dict(
        cohort="joint",
        primary=primary,
        reference=other,
        totals={"pooled": {primary: {"50": 512, "n": 1024}, other: {"50": 256, "n": 1024}}},
        primary_minus_other_pp={"pooled": {pair: dict(n=1024, ci95=[22.0, 29.0], difference=25.0)}},
    )
    assert study.reach_summary(info)["difference"] == 25.0
    with pytest.raises(ValueError):
        study.reach_summary(dict(info, cohort="confirm"))
    info["totals"]["pooled"][primary]["50"] = 610
    with pytest.raises(ValueError):
        study.reach_summary(info)


def test_novel_summary_keeps_units_and_both_controls():
    def outcome(difference):
        return dict(
            difference=difference, ci95=[difference - 0.1, difference + 0.1], n=967, units=53
        )

    a = study.LEAD
    b = study.RAW
    c = "fiber13_written"
    scores = {a + "_vs_" + c: {"clips_novel": {"spoken": outcome(3.0)}}}
    rows = []
    for name, spoken in ((a, 0.13), (c, 0.1), (b, 0.13)):
        for metric, value in (
            ("spoken", spoken),
            ("error_audio", 0.7),
            ("error_passive", 0.69),
            ("error_wrong_audio", 0.72),
        ):
            rows.append(dict(model=name, mean=value, method=metric, subset="novel", queries=967))
            rows.append(
                dict(model=name, mean=value + 0.3, method=metric, subset="all", queries=1769)
            )
        scores[name + "_controls"] = {
            "clips_novel": {
                "error_audio_vs_error_passive": outcome(0.01),
                "error_audio_vs_error_wrong_audio": outcome(-0.02),
            }
        }
    result = study.narration_summary({"paired": scores}, rows)
    assert result["spoken_pp"]["difference"] == 3.0
    for name in (a, b):
        assert result[name + "_vs_passive"]["difference"] == 0.01
        assert result[name + "_vs_wrong_audio"]["difference"] == -0.02
    broken = deepcopy(rows)
    broken[0]["queries"] = 1769
    with pytest.raises(ValueError):
        study.narration_summary({"paired": scores}, broken)
