"""Synthetic checks for sampling uncertainty, pairing, and deadline accounting."""

import csv
import io

import numpy as np
import pytest

from experiments.shared import challenge as c
from experiments.shared import confirm_report as report


def test_design_grid_and_checks():
    assert sum(c.SIZES[k] for k, _, _ in c.grid()) == c.TOTAL == 164352
    assert len({c.filename(*key) for key in c.grid()}) == 243
    assert len(c.PRIMARY) == 8 and c.CONFIDENCE == pytest.approx(0.99375)
    assert set(k for k, _, a in c.grid() if a == "e5") == {"generated"}
    assert len(set(c.FITS)) == 3
    assert all(len(x) == 64 for x in c.inputs().values())


def test_family_bootstrap_weights_cases_and_groups_fits():
    # One 2-case group has a positive effect on both rows. A single
    # negative case is a second group. Repeating either family twice gives
    # ±100, sampling both once gives 100/3. The 3 fits stay together.
    delta = np.array([[3, -3], [3, -3], [-3, 3]])
    sampled = report.resample(delta, [0, 0, 1], np.random.default_rng(77), 50000)
    assert np.array_equal(sampled[:, 0], -sampled[:, 1])
    values, n = np.unique(sampled[:, 0], return_counts=True)
    np.testing.assert_allclose(values, [-100, 100 / 3, 100])
    np.testing.assert_allclose(n / len(sampled), [0.25, 0.5, 0.25], atol=0.01)


def test_first_deadline_includes_last_command():
    a = np.array([[0, 1, 50], [25, 26, 50]])
    b = np.array([[50, 0, 0], [25, 50, 26]])
    out = report.record(a)
    assert out["capped"] == pytest.approx(202 / 6)
    assert out["by"][24] == 2 and out["by"][25] == 3
    assert out["by"][-1] == 5 and out["by"][-2] == 3
    assert report.paired(a, b)["by50"] == dict(wins=2, losses=1, pp=16.6666667)


def test_full_synthetic_ledger():
    table = c.draws()
    s = io.StringIO()
    out = csv.writer(s, lineterminator="\n")
    out.writerow([*report.KEY, *[f"{a}_{i}" for a in c.ALL for i in c.FITS]])
    for panel, rows in table.items():
        fields = [
            (1 if a == "shared" else 0) if a in c.arms(panel) else "" for a in c.ALL for _ in c.FITS
        ]
        for row in rows:
            out.writerow([*[row[k] for k in report.KEY], *fields])
    text = s.getvalue()
    result = report.results(text, table, {}, "artificial", n=50)
    assert result["panels"]["fresh"]["cases"] == 320
    assert result["panels"]["extreme"]["cases"] == 512
    assert result["panels"]["reserve"]["arms"]["shared"]["solved"] == 768
    assert result["panels"]["generated"]["arms"]["e5"]["cases"] == 3072
    assert len(result["primary"]) == 8
    for test, (k, v) in zip(result["primary"], c.PRIMARY, strict=True):
        assert (test["panel"], test["control"]) == (k, v)
        assert test["interval_pp"] == [100.0, 100.0]
    with pytest.raises(ValueError, match="Schedule"):
        report.decode(text.replace("reserve_cube", "other", 1), table)
