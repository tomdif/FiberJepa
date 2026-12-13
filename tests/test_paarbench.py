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


def test_response_selection_and_shift_are_separate():
    from experiments.paarbench.analyze_adapters import decode_first, records

    info, table = records("response")
    hits, tuning = decode_first("response", info, table)
    assert (hits["pushobj_shift"] > 0).sum() == 153
    assert "pushobj_shift" not in tuning
    assert [v["hits"] for v in tuning["pushobj"]] == [113, 118, 113]
    info["pushobj_shift"]["params"]["ridge"] = 10.0
    with pytest.raises(ValueError, match="inherited"):
        decode_first("response", info, table)


@pytest.mark.parametrize("kind", ["chart", "delta"])
def test_fixed_adapter_does_not_get_a_rate_sweep(kind):
    from experiments.paarbench.analyze_adapters import decode_first, records

    # Build a fixed-parameter decoder fixture from the existing row order.
    info, table = records("response")
    test_only = "\n".join(r for r in table.splitlines() if not r.startswith("select"))
    params = dict(pred_lr=0.002, mix=0.8, steps=5, horizon=5, memory=6)
    for part in info.values():
        part.update(params=params, selection_cost_basis="authored", selection_cost_columns=0)
        part["columns"] = {k: row for k, row in part["columns"].items() if k.startswith("test")}
        for row in part["columns"].values():
            row.update(params=params, tag="fiber_" + kind)
    _, tuning = decode_first(kind, info, test_only)
    assert not tuning
    info["pushobj_shift"]["selection_cost_basis"] = "inherited"
    with pytest.raises(ValueError, match="fixed " + kind.title()):
        decode_first(kind, info, test_only)
    info["pushobj_shift"]["selection_cost_basis"] = "authored"
    params["pred_lr"] = 0.008
    with pytest.raises(ValueError, match="fixed " + kind.title()):
        decode_first(kind, info, test_only)


def test_adapter_grid_ties_and_expansions():
    from experiments.paarbench.analyze_adapters import selection

    cols = {f"test{s}": {} for s in (100, 200, 300)}
    for i, (ridge, score) in enumerate(
        zip([0.1, 1.0, 10.0, 100.0], [0.5, 0.6, 0.7, 0.7], strict=True)
    ):
        cols[f"select{i:02d}"] = dict(
            params=dict(ridge=ridge), success=score, wall_seconds=4.0, n=200
        )
    assert len(selection("response", cols, {"ridge": 10.0})) == 4
    with pytest.raises(ValueError, match="Winner"):
        selection("response", cols, {"ridge": 100.0})


def test_switch_counts_keep_misses_and_delay_separate():
    from experiments.paarbench.switches import paired

    a = np.array([5, 10, 20, -1, 100, -1, 15])
    b = np.array([5, 15, 10, 15, -1, -1, 100])
    assert paired(a, b, 25) == dict(
        total=7, current=4, previous=4, gains=1, losses=1, earlier=1, later=1, same=1, neither=2
    )
    assert paired(a, b, 100) == dict(
        total=7, current=5, previous=5, gains=1, losses=1, earlier=2, later=1, same=1, neither=1
    )
