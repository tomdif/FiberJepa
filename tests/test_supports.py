"""Tower goal interpretation uses public observations in metres."""

import numpy as np
import pytest

from experiments.packing import column_study, columns, support_study, supports


def test_dangling_top():
    g = np.array([[0.4, 0.1, 0.172215], [0.4, 0.1, 0.060], [0.4, 0.1, 0.020], [0.4, 0.1, 0.100614]])
    before = g.copy()
    fixed = supports.project(g)
    assert fixed[0, 2] == pytest.approx(0.140614)
    np.testing.assert_array_equal(fixed[1:], g[1:])
    np.testing.assert_array_equal(fixed[:, :2], g[:, :2])
    np.testing.assert_allclose(supports.scaled(g * 10), fixed * 10)
    np.testing.assert_array_equal(g, before)


def test_complete_columns_recover_rank_with_translation_and_reordering():
    goal = np.array(
        [[0.407, 0, 0.244], [0.38, 0, 0.02], [0.38, 0, 0.0601], [0.39, 0, 0.1], [0.48, 0, 0.02]]
    )
    answer = goal.copy()
    answer[:4, 0] = 0.38
    answer[:4, 2] = [0.14, 0.02, 0.06, 0.10]
    for order in (np.arange(5), np.array([4, 0, 3, 2, 1])):
        obs = goal[order] * 10 - [4.25, 0, 0]
        np.testing.assert_allclose(
            columns.scaled(obs), answer[order] * 10 - [4.25, 0, 0], atol=1e-12
        )
    np.testing.assert_allclose(columns.project(answer), answer, atol=1e-12)


def test_refuse_ambiguous_or_missing_support():
    g = np.array([[0.3, 0.1, 0.02], [0.3, 0.1, 0.16], [0.3, 0.1, 0.16], [0.5, 0.1, 0.16]])
    np.testing.assert_array_equal(columns.project(g), g)
    np.testing.assert_array_equal(supports.project(g), g)
    for f in (supports.project, columns.project):
        with pytest.raises(ValueError):
            f(np.array([[0, 0, np.nan]]))


def test_independent_streams():
    assert column_study.spec()["base"] == support_study.verify()
    assert len(column_study.verify()) == 64
    assert not set(column_study.design()[0]) & set(support_study.design()[0])
