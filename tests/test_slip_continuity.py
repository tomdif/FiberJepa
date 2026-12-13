import csv
import io

import numpy as np
import pytest
import torch

from experiments.slip import continuity as design
from experiments.slip import continuity_report as report
from experiments.slip.compatible import CHECKS, weight


def test_grip_samples_do_not_reuse_older_schedules_or_pair_members():
    grips = np.asarray(design.coefficients(), np.float32)
    old = design.surface
    exclude = np.asarray([*old.FRICTION, *old.LEVELS, *np.ravel(old.coefficients())], np.float32)
    assert grips.shape == (128, 2)
    assert np.array_equal(grips, np.asarray(design.coefficients(), np.float32))
    assert (grips[:, 0] >= 0.04).all() and (grips[:, 0] <= 0.24).all()
    assert (grips[:, 1] >= 0.40).all() and (grips[:, 1] <= 0.95).all()
    assert np.unique(grips).size == grips.size
    assert not np.isin(grips, exclude).any()
    for k in (0, 1):
        for policy in design.POLICIES:
            assert design.route(policy, k) == design.route(policy + "_wrong", 1 - k) == (policy, k)
        assert design.route("reset", k) == ("reset", None)


def test_compatibility_uses_the_direction_and_caps_old_evidence():
    prior = torch.tensor([[2.0, -2.0, 8.0]]).expand(3, -1)
    current = torch.tensor([[0.0, 0.0, 0.0], [1.0, -1.0, 1.0], [-3.0, 3.0, 1.0]])
    expected = torch.tensor([[0.0], [1.0], [-1.0]])
    for tag in CHECKS:
        gain, dot = weight(tag, prior, current)
        torch.testing.assert_close(dot, expected)
        assert (gain >= 0).all() and (gain <= 0.5).all()
        assert abs(gain[0] - (0.05 if tag == "hint" else 0.0)) < 1e-6
        assert gain[1] > 0.499
        if tag == "late":
            assert gain[1] == gain[2]
        else:
            assert gain[2] < 1e-6
    assert torch.isfinite(weight("agree", prior * 0.0, current)[0]).all()
    with pytest.raises(ValueError, match="Unknown"):
        weight("perfect", prior, current)


def test_both_source_cases_reuse_the_same_reference(monkeypatch, tmp_path):
    lock = tmp_path / "lock.json"
    lock.write_text("{}")
    monkeypatch.setattr(report, "LOCK", lock)
    monkeypatch.setattr(report, "COUNT", 2)
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(report.COLS)
    levels = design.coefficients()[:3]
    for j, grips in enumerate(levels):
        for tag, seed in design.runs():
            for k, mu in enumerate(grips):
                for i in range(2):
                    good = tag == "agree" and k == 1 and i == 0
                    w.writerow([j, i, tag, seed, design.LEVEL[k], mu, 16, 25 if good else -1])
    text = f.getvalue()
    raw = report.decode(text, levels)
    r = report.score(raw, 100)
    assert r["attempts"] == 3 * 2 * 2 * (1 + 3 * 9)
    assert r["arms"]["previous"]["pooled"]["n"] == 12
    assert r["arms"]["agree"]["higher"]["hits"] == 9
    out = r["contrasts"]
    row = out["either__reset"]["pooled"]
    assert row["n"] == 72 and row["reference_trials"] == 36 and row["wins"] == 9
    assert row["family_interval_pp"] == [12.5, 12.5]
    assert row["by_fit_pp"] == [12.5] * 3 and row["improved_pairs"] == 3
    assert out["agree_wrong__reset"]["pooled"]["within_tolerance"]
    assert sum(t["primary"] for a in out.values() for t in a.values()) == 5
    assert out["agree__reset"]["pooled"]["family_interval_pp"] == [25.0, 25.0]
    with pytest.raises(ValueError, match="Bad hold"):
        report.decode(text.replace(",16,25", ",17,25"), levels)
    with pytest.raises(ValueError, match="order"):
        report.decode(text.replace("agree_wrong", "agree"), levels)
    with pytest.raises(ValueError, match="Extra"):
        report.decode(text + "row", levels)
