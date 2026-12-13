"""Check the single-weight pilot and every validation replay independently."""

import csv
from copy import deepcopy

import numpy as np
import pytest

from experiments.shared.pilot import CSV, DETAIL, GROUPS, TASKS, main
from experiments.shared.transcript import DOCS, check_trial, counts, read, sha


def test_shared_policy_results():
    main(None, False)
    result = read(DETAIL)
    assert result["trials"] == 4096
    for rule in GROUPS[2:]:
        assert result["policies"][rule]["ckpt"] == result["pooled_weights"]
    assert result["scores"]["cold"]["bare"]["all"]["solved"] == 247
    assert result["scores"]["cold"]["specialist"]["all"]["solved"] == 254
    assert result["scores"]["past"]["bare"]["all"]["solved"] == 249


def test_complete_failure_replays():
    table = read(DOCS / "pilot-misses.json")
    assert table["history"] == "cold" and table["method"] == "bare"
    with CSV.open() as f:
        records = [r for r in csv.DictReader(f) if r["history"] == "cold"]
    for task in TASKS:
        rows = [r for r in records if r["task"] == task]
        failures = [(k, int(row["row"])) for k, row in enumerate(rows) if row["bare"] == "0"]
        subset = table["misses"].get(task, [])
        assert [(r["index"], r["row"]) for r in subset] == failures
    push = table["misses"]["pusht"]
    assert len(push) == 8
    for r in push:
        t, b, a, p, g = np.array(r["trace"]).T
        assert len(t) == 50
        assert np.allclose(np.hypot(t, b), p)
        assert np.allclose(np.maximum(a, p) / 20, g) and g.min() >= 1
        assert r["best"] == int(g.argmin()) + 1
        assert int(((b < 20) & (a < 20)).sum()) == r["block_ok"]
        assert r["pose_alone"] == r["block_ok"]
        if r["index"] != 25:
            assert t[24] < 10 and all(r["visible"])
    assert [r["block_ok"] for r in push] == [0, 50, 0, 0, 5, 7, 11, 0]
    arm = table["misses"]["reacher"][0]
    assert np.asarray(arm["trace"])[:, :2].max(1).min() == arm["best"] > arm["tolerance"]


def test_rollout_record_tampering():
    sample = dict(
        row=10,
        episode=1,
        start=0,
        first_hit=1,
        success=True,
        actions=[[0.0, 0.0]],
        actions_sha256=sha(bytes(50 * 2 * 4)),
    )
    assert check_trial(sample, "tworoom") == (10, 1, 0, 1)
    for change in [
        dict(actions=[[5.0, 0.0]]),
        dict(first_hit=0),
        dict(success=False),
        dict(actions_sha256=""),
    ]:
        with pytest.raises(ValueError):
            check_trial({**deepcopy(sample), **change}, "tworoom")
    with pytest.raises(ValueError):
        counts([0, 12, 53])
