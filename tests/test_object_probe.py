"""Object probes do not learn from evaluation examples, ties or repeats."""

import itertools

import numpy as np
import pytest

from experiments.multimodal import object_probe as obj


def test_support_reproducible_and_one_per_photo():
    owner = np.repeat(np.arange(900), np.arange(900) % 5 + 1)
    rows = obj.support(owner, 512)
    assert len(np.unique(owner[rows])) == 512
    assert np.array_equal(obj.support(owner, 512), rows)
    with pytest.raises(ValueError):
        obj.support(owner[::-1], 512)


def test_training_centering_and_constant_columns():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(53, 13))
    x[:, -1] = 3
    y = rng.random((53, 3)) > 0.65
    scores = obj.fit(x, y, x[:3])
    z = np.r_[x[:3], x[4:7] + 30]
    np.testing.assert_allclose(obj.fit(x, y, z)[:3], scores)
    np.testing.assert_allclose(obj.fit(10 * x + 2, y, 10 * x[:3] + 2), scores)
    np.testing.assert_allclose(obj.fit(np.ones_like(x), y, z)[0], y.mean(0))


def test_rank_order_and_grouped_precision():
    s = np.array([[4.0, 7], [4, 7], [3, 8], [1, 6]])
    labels = np.array([[1, 0], [0, 1], [1, 0], [0, 0]], bool)
    for ids in itertools.permutations(range(4)):
        rows = list(ids)
        order, y, tied = obj.ranked(s[rows], labels[rows])
        assert np.array_equal(np.take_along_axis(labels[rows].T, order, axis=1), y)
        np.testing.assert_allclose(obj.average_precision(y, tied), [(0.5 + 2 / 3) / 2, 1 / 3])


def test_bootstrap_multiplicities_match_explicit_replication():
    rng = np.random.default_rng(10)
    s = rng.integers(0, 12, (40, 8))
    labels = rng.random(s.shape) > 0.7
    labels[:, 0] = False
    for _ in range(30):
        row = rng.integers(len(s), size=len(s))
        order, y, last = obj.ranked(s, labels)
        weights = np.bincount(row, minlength=len(s))[order]
        got = obj.average_precision(y, last, weights)
        _, true, end = obj.ranked(s[row], labels[row])
        np.testing.assert_allclose(got, obj.average_precision(true, end))
        assert got[0] == 0
    with pytest.raises(ValueError):
        obj.average_precision(y, last, -weights)
    with pytest.raises(ValueError):
        obj.average_precision(y, np.zeros_like(last))


def test_fast_clustered_ap_on_ties_matches_slow_counting():
    from experiments.multimodal import object_report as report

    rng = np.random.default_rng(935)
    scores = rng.integers(5, size=(29, 9))
    truth = rng.random(scores.shape) > 0.6
    truth[:, 0] = False
    scores[:, 1] = 1
    order, hits, end = obj.ranked(scores, truth)
    draws = report.sampling(len(scores), 256)
    actual = report.resample((order, hits, end), draws)
    ref = [obj.average_precision(hits, end, d[order]).mean() for d in draws]
    np.testing.assert_allclose(actual, ref)
    with pytest.raises(ValueError):
        report.resample((order, hits, end), draws[:, :-1])


def test_photo_recovery_rejects_missing_or_replaced_ranks():
    from experiments.multimodal import object_report as report

    rng = np.random.default_rng(120)
    x = rng.normal(size=(55, 80))
    target = rng.random(x.shape) < 0.15
    order, y, end = obj.ranked(x, target)
    order = order.astype(np.uint16)
    assert np.array_equal(report.unrank(order, y), target)
    order[1, 0] = order[1, 1]
    with pytest.raises(ValueError):
        report.unrank(order, y)
    packed = np.packbits(np.stack((y, end)), axis=-1)
    assert np.array_equal(report.unpack(packed, len(x))[0], y)
    packed[0, 0, -1] |= 1
    with pytest.raises(ValueError):
        report.unpack(packed, len(x))
