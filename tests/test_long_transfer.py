"""Exercise the complete registration, case weighting and deadline checks on synthetic results."""

import csv
import io

import numpy as np
import pytest

from experiments.shared import transfer_lock as study
from experiments.shared import transfer_report as report


def test_separate_studies_and_paired_observations():
    data, digest = study.lock()
    assert data["total"] == 27648 and data["short"] == 16128
    assert len(digest) == 64 and len(data["traces"]) == len(set(data["traces"])) == 33
    assert data["bootstrap"]["level"] == pytest.approx(0.99375)
    assert len(data["primary"]) == 8
    assert all(
        len(set(p["ckpt"] for p in methods.values())) == 2 for methods in data["policies"].values()
    )
    for panel in study.N:
        rows = study.draws(panel)
        first = study.draws(panel, True)
        assert not set(x["family"] for x in first) & set(x["family"] for x in rows)
        if panel == study.PUSH:
            assert len(set(r["family"] for r in rows)) == 108
            assert sum(not r["practice"] for r in rows) == 213


def test_family_draws_retain_repeated_training_fits():
    # Compare the optimized grouped computation to a small literal cluster bootstrap.
    groups = [5, 5, 9, 2, 9, 5, 3]
    diff = np.array([[2, 1], [0, -1], [-2, 0], [2, 2], [1, -2], [1, 1], [0, 0]])
    rng = np.random.default_rng(7123)
    actual = report.clustered(diff, groups, rng, 1041)
    other = np.random.default_rng(7123)
    ids = np.unique(groups)
    sample = ids[other.integers(len(ids), size=(1041, len(ids)))]
    reference = []
    for seq in sample:
        rows = np.concatenate([diff[groups == g] for g in seq])
        reference.append(100 * rows.mean(0) / 3)
    np.testing.assert_allclose(actual, reference, atol=1e-12)


def test_count_only_native_success_at_or_before_the_limit():
    first = np.array([[0, 90, 75], [76, 0, 50]])
    control = np.array([[89, 90, 0], [0, 0, 75]])
    assert report.pair(first, control, 75)["wins"] == 1
    assert report.pair(first, control, 75)["losses"] == 0
    assert report.pair(first, control, 90)["wins"] == 2
    assert report.pair(first, control, 90)["losses"] == 1
    out = report.describe(first, 90)
    assert out["solved"] == 4 and out["fits_solved"] == [0, 0, 2, 0]
    assert out["capped_mean"] == pytest.approx(471 / 6)
    assert out["by_command"][74:76] == [2, 3] and out["by_command"][-1] == 4


def test_complete_synthetic_long_ledger_and_swapped_case():
    work = io.StringIO()
    w = csv.writer(work, lineterminator="\n")
    w.writerow(report.HEAD)
    ids = {k: study.draws(k) for k in study.N}
    for panel, seed, method in study.grid():
        for row in ids[panel]:
            w.writerow(
                [
                    panel,
                    *(row[k] for k in report.ID),
                    method,
                    seed,
                    90 if method == "unified" else 0,
                ]
            )
    text = work.getvalue()
    tables = report.decode(text)
    results = report.contrasts(tables, ids, n=51)
    for r in results:
        target = 100 if r["method"] == "unified" else 0
        assert r["adjusted_pp"] == [target, target] and r["supported"] == (target > 0)
    with pytest.raises(ValueError, match="Source order"):
        report.decode(text.replace("distance,0,", "distance,2,", 1))
    with pytest.raises(ValueError, match="First hit"):
        report.decode(text.replace("unified,0,90", "unified,0,91", 1))
