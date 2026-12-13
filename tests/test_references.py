"""Uncertainty and aggregation for fixed public panels."""

import numpy as np
import pytest

from experiments.references.analysis import as_csv, cost_report, paired
from experiments.references.droid import report as clip_stats
from experiments.references.simulator import report


def test_pairing_does_not_duplicate_a_source():
    a = paired([1.0, 1.0, -1.0, -1.0], [0, 0, 0, 0], draws=100)
    assert a["interval95"] == [0.0, 0.0] and a["sources"] == 1
    b = paired([1.0, 1.0, -1.0], [11, 11, 73], draws=5000)
    assert b["interval95"] == [-1.0, 1.0]
    assert b["delta"] == pytest.approx(1 / 3)
    assert b["higher"] == 2 and b["lower"] == 1 and b["equal"] == 0


def test_simulator_censoring_and_inclusive_cutoffs():
    counts = report(np.array([[3, 0], [2, 5], [4, 5]]), (0, 1, 2), 5)
    assert counts["distinct_solved_all"] == 1
    assert counts["by_cap"] == {"1": 0, "2": 1, "3": 2, "4": 3, "5": 5}
    assert counts["mean_commands_capped"] == 4.0
    assert counts["median_first_success"] == 4


def test_clip_weighting_is_independent_of_repetitions():
    scale = np.linspace(0.1, 0.4, 16)
    scores = np.random.default_rng(71).normal(size=(3, 16))
    for key in ("mean_skill", "median_of_clip_means", "pooled_skill", "mean_distance_m"):
        assert clip_stats(scores, scale)[key] == pytest.approx(
            clip_stats(np.repeat(scores[:, None], 3, axis=1), scale)[key]
        )


def test_solve_accounting_requires_real_records():
    record = dict(
        horizon=4, level=1, n_iters=[3], num_samples=8, wall_clock=4.5, wall_clock_per_env=[4.4]
    )
    result = cost_report([[record], [record, record]])
    assert result["cases"] == 2 and result["by_level"]["1"]["samples_times_iterations"] == 72
    with pytest.raises(ValueError, match="Missing solve"):
        cost_report([[]])
    assert as_csv([dict(a=3, b=None)]) == "a,b\n3,\n"
