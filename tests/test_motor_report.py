"""Sampling and aggregation for motor forecasts."""

import numpy as np

from experiments.multimodal import motor_evaluate as ev
from experiments.multimodal import motor_report as report


def test_window_sample_fixed_and_all_pairs():
    rows = np.arange(8192) * 11 + 2
    np.testing.assert_array_equal(ev.indices("shear", "pairs", rows), rows)
    keep = ev.indices("shear", "test", rows)
    assert len(keep) == 4096 and (np.diff(keep) > 0).all()
    np.testing.assert_array_equal(keep, ev.indices("shear", "test", rows))
    ids = np.array([4, 3, 3, 2, 4, 1, 5])
    order = ev.scramble(ids)
    assert (ids[order] != ids).all()
    np.testing.assert_array_equal(np.sort(order), np.arange(len(ids)))


def test_whole_episodes_and_estimator_order():
    scores = np.array([[1.0, 1.0, 16.0], [0.0, 0.0, 0.0]])
    units = np.array([0, 0, 1])
    boot = report.sample(scores, units, seed=44, draws=512)
    assert boot.shape == (2, 512) and not boot[1].any()
    # Resample the two groups, preserving the double weight of the first.
    np.testing.assert_allclose(np.unique(boot[0]), [1.0, 6**0.5, 4.0])
    losses = np.ones((len(ev.MODELS), 3))
    losses[report.GROUPS["joint"]] = np.array([1.0, 4.0, 9.0])[:, None]
    estimates, _ = report.primary(losses, units, 3)
    assert estimates["parent"] == {"mean": -100.0, "ci95": [-100.0, -100.0]}


def test_credit_ties_and_alignment():
    y = np.tile([1.0, 1.0, 1.0, 2.0], (len(ev.MODELS) + 1, 1))
    y[ev.MODELS.index("response_mean_s0")] = 0
    r = report.order_intervals({"cart": y}, 7)
    assert r["mean_s0"]["mean"] == 25.0
    assert r["numeric"]["ci95"] == [0.0, 0.0]
