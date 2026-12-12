"""Checks of pair counts, dependence and camera diagnostics using artificial scores."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.transfer.analyze import (
    CELLS,
    GROUPS,
    check_lock,
    check_trace,
    contrast,
    decode,
    interval,
    sensing,
    summarize,
)
from experiments.transfer.design import BODIES, CAMERAS, METHODS, SEEDS, N, sample


def test_registered_factorial_design():
    check_lock()
    assert [len(g) for g in GROUPS.values()] == [1, 3, 2, 6]
    assert sorted(i for group in GROUPS.values() for i in group) == list(range(12))
    assert len(BODIES) * len(CAMERAS) == len(CELLS) == 12
    assert len(SEEDS) * 12 * len(METHODS) * N == 34560


def test_first_entry_may_fail_to_hold():
    e = np.full((1, 3, N, 4), 16, dtype=int)
    hit = np.full_like(e, 25)
    hit[0, 0, :10, 2] = -1
    summary = summarize(e, hit)
    assert summary["arms"]["smooth"]["entered"] == 3 * N
    assert summary["arms"]["smooth"]["by_seed"] == [230, 240, 240]
    assert summary["versus"]["smooth"] == dict(points=1.388889, wins=10, losses=0, ties=710)
    assert summary["arms"]["smooth"]["mean_commands_capped"] == 25.0


def test_resampling_unit_is_the_base_task():
    diff = np.zeros(N)
    diff[0] = 0.5
    draws = np.array([[0] * N, [1] * N])
    assert interval(diff, draws, 0.975) == [0.625, 49.375]
    with pytest.raises(ValueError):
        interval(np.tile(diff, 3), draws, 0.975)
    assert contrast(np.array([True, True]), np.array([False, True]))["points"] == 50.0


def test_planar_localization_and_command_coordinates_are_distinct():
    pairs = sample(10).astype(float)
    for name, view in CAMERAS.items():
        p = (view.project(pairs[..., :2]) + 0.5) * 224 / 512 - 0.5
        c = (view.project(pairs[..., 2:4]) + 0.5) * 224 / 512 - 0.5
        angle = pairs[..., 4:5] + 0.3
        obs = np.concatenate([p, c, np.cos(angle), np.sin(angle)], axis=2)
        diag = sensing(pairs, name, obs)
        assert diag["median_projected_pusher_px"] == 0
        assert diag["median_angle_deg"] == 0
        if name == "original":
            assert diag["median_translation_px"] == 0
        else:
            assert diag["median_translation_px"] > 0


def test_malformed_or_missing_evidence_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Results header"):
        decode("wrong\\n", "wrong\\n")
    with pytest.raises(FileNotFoundError):
        check_trace(tmp_path, "missing", None, "tee")
