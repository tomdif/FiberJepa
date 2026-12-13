import csv
import io

import numpy as np
import pytest
import torch

from experiments.tempo import extension_report as report
from experiments.tempo.backup import chance, horizon
from experiments.tempo.extension_panel import paired


def test_trigger_and_contingency_budget():
    p = torch.tensor([[0.0, 0.002, 0.04, 0.41], [0.0, 0.0, 0.0, 0.0]])
    t = torch.tensor([[2.0], [1.0]])
    assert (chance(p, t) < 0.002).flatten().tolist() == [False, True]
    assert horizon(t, p, False).flatten().tolist() == [7.0, 6.0]
    assert horizon(t, p, True).flatten().tolist() == [4.0, 6.0]


def test_command_prefix_is_checked():
    ref = {
        k: np.zeros((1, 40, 2))
        for k in ("goal", "geometry", "matrix", "estimated", "observation", "actions")
    }
    new = {k: a.copy() for k, a in ref.items()}
    new["actions"][:, 16] = 1
    paired(ref, new, "grace")
    new["actions"][:, 15] = 1
    with pytest.raises(ValueError, match="Early"):
        paired(ref, new, "spin")
    paired(ref, new, "check")
    new["observation"][:, 0] = 1
    with pytest.raises(ValueError, match="Start"):
        paired(ref, new, "rare")


def test_budget_boundary_and_sign():
    entry = np.array([15, 16, 17, 25, 26, -1]).reshape(2, 1, 3)
    finish = np.array([24, -1, 26, 34, 35, -1]).reshape(entry.shape)
    _, row = report.outcomes(entry, finish, 25)
    assert [row[k] for k in ("solved", "lost_hold", "late", "never")] == [1, 1, 2, 2]
    assert report.sign_p(6, 0) == 0.03125
    assert report.sign_p(0, 6) == 0.03125
    assert report.sign_p(0, 0) == 1.0


def test_paired_aggregation(monkeypatch):
    monkeypatch.setattr(report, "PAIRS", 3)
    monkeypatch.setattr(report, "COUNT", 2)
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(report.COLS)
    for j in range(3):
        for s in report.SEEDS:
            for a in report.ARMS:
                for i in range(2):
                    changed = a == "spin" and i == 1
                    w.writerow([j, i, s, a, 18, 27 if changed else 31, 17 if changed else -1])
    r = report.analyze(f.getvalue(), 100)
    primary = r["comparisons"]["spin__grace"]["30"]
    assert r["positive_primary"] and primary["primary"]
    assert primary["interval95_pp"] == [50.0, 50.0]
    assert primary["wins"] == 9 and primary["pair_wins"] == 3
    assert not r["comparisons"]["spin__grace"]["25"]["primary"]
    with pytest.raises(ValueError, match="Divergence"):
        report.load(f.getvalue().replace("27,17", "27,-1"))
