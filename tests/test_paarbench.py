"""Tests for pairing, threshold conventions and trace integrity."""

import hashlib
import json

import numpy as np
import pytest

from experiments.paarbench.analyze_frozen import audit
from experiments.paarbench.paired import clustered, summary
from experiments.paarbench.references import baseline, cases, trace
from experiments.paarbench.registry import check


def test_paired_references():
    check()
    panel = "pushobj_shift"
    rows = cases(panel)
    assert len(rows) == 450
    assert len({(k[1], k[5], k[6]) for k in rows}) == 3 * 142
    gold = baseline(panel)
    assert summary(gold["frozen"])["hits"] == 135
    assert summary(gold["adajepa_v2"])["hits"] == 184


def test_cluster_keeps_offsets_and_balances_shapes():
    out = clustered(
        np.array([1, 1, 2]), np.array([[1.0], [0.0], [-1.0]]), np.array(["a", "a", "b"]), n=32
    )
    assert out == [{"change_pp": -25.0, "interval_pp": [-25.0, -25.0]}]


def test_strict_joint_threshold_and_action_hash():
    u = np.zeros((100, 2), dtype="<f4")
    checks = [[False, 12.0, 16.0, 0.0, 0.0], [False, 0.0, 0.0, np.pi / 9, 0.0]] + [
        [True, 4.0, 2.0, 0.01, 0.0]
    ] * 18
    row = dict(
        commands=u.tolist(),
        action_sha256=hashlib.sha256(u.tobytes()).hexdigest(),
        first=15,
        checks=checks,
    )
    assert audit(row) == 15
    row["checks"][0][0] = True
    with pytest.raises(ValueError, match="Score"):
        audit(row)
    row["commands"][2][1] = 0.5
    with pytest.raises(ValueError, match="hash"):
        audit(row)


def test_incomplete_miss_is_invalid(tmp_path):
    p = tmp_path / "episodes.jsonl"
    row = dict(episode_local=0, replan=0, success=False, cumulative_success=False)
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError):
        trace(p, 1)
    p.write_text(
        json.dumps(row)
        + "\n"
        + json.dumps({**row, "replan": 1, "success": True, "cumulative_success": True})
        + "\n"
    )
    assert trace(p, 1) == [10]
