"""Surface search and vertical parking are separate choices."""

import numpy as np

from experiments.packing import parking, rebuild
from experiments.packing import parking_report as report
from experiments.packing import parking_study as study


def test_stream_restored():
    assert len(study.verify()) == 64
    before = study.layouts.SALT.copy()
    with study.stream():
        assert study.layouts.SALT[study.SPLIT] == study.SALT
    assert study.layouts.SALT == before


def test_exposed_completed_low_column_only():
    g = np.array([[0.32, 0, 0.02], [0.32, 0, 0.06], [0.5, 0.15, 0.02]])
    x = g.copy()
    np.testing.assert_allclose(parking.platform(x, g, 2), [0.32, 0, 0.1])
    x[0, 0] += 0.007
    assert parking.platform(x, g, 2) is None
    x[0, 0] = 0.32
    x[1, 0] += 0.08
    assert parking.platform(x, g, 2) is None
    x = g.copy()
    x[2] = [0.32, 0, 0.10]
    assert parking.platform(x, g, 2) is None


def test_floor_space_and_support_counts():
    g = np.array([[0.425, 0, 0.02], [0.315, 0.15, 0.02]])
    x = g[::-1].copy()
    site, d = parking.horizontal(x, g, 1)
    assert 0.264 - 1e-8 <= site[0] <= 0.586 + 1e-8 and abs(site[1]) <= 0.335 + 1e-8
    assert site[2] == 0.02
    assert d > 0.10 and np.isclose(d, rebuild.gap(site[None], np.vstack((x, g))).min())
    a = np.zeros((5, 9))
    a[:, 2] = [1, 0, 1, 0, 1]
    a[:, -1] = [0.02, 0.10, 0.06, 0.06, 0.1]
    assert report.counts(a) == dict(moves=5, temporary=3, elevated=2, used=1, stacked=1)
    assert report.counts(a[1:2])["stacked"] == 0
