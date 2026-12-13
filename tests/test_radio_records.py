import copy
import json

import pytest

from experiments.behavior.records import (
    LOCK,
    LOCK_HASH,
    TIMEOUT,
    TRAIN,
    declaration,
    deltas,
    digest,
    measure,
    proposals,
    read,
    table,
    training,
)


def test_all_pilots_and_hash():
    raw = read(TRAIN)
    rows = training(raw)
    assert len(rows) == 70
    assert sum(r["success"] for r in rows) == 31
    assert sum(r["reason"] == TIMEOUT for r in rows) == 8
    assert table(rows) == TRAIN.with_suffix(".csv").read_text()
    raw["A"]["scores"][0]["record"]["success"] = True
    with pytest.raises(ValueError, match="Changed training"):
        training(raw)


def test_metadata_and_lock():
    assert digest(LOCK) == LOCK_HASH
    assert json.loads(LOCK.read_text())["design"] == declaration()
    record = read(TRAIN)["D"]["scores"][0]["record"]
    record["time"]["simulator_time"] += 1
    with pytest.raises(ValueError, match="30 Hz"):
        measure(record)


def test_later_proposals_excluded():
    action = dict(
        before=0,
        phase="approach",
        alignment=None,
        attempts=0,
        detours=1,
        frame="a" * 64,
        actions=[[0.0] * 23 for _ in range(6)],
    )
    reach = dict(action, before=6, attempts=1, phase="reach")
    batch = [action, reach]
    assert proposals(batch, 6)["first_reach_before"] == -1
    assert proposals(batch, 6)["later_chunks"] == 1
    assert proposals(batch, 7)["first_reach_before"] == 6
    broken = copy.deepcopy(batch)
    broken[1]["actions"][2][1] = float("inf")
    with pytest.raises(ValueError, match="Commands"):
        proposals(broken, 7)
    with pytest.raises(ValueError, match="Missing proposed"):
        proposals(batch, 13)


def test_deltas_pair_even_if_order_changes():
    rows = [
        dict(policy=p, instance=i, success=int(i % 3 == j), initial_hash=i)
        for j, p in enumerate(["fiber", "linear"])
        for i in range(301, 311)
    ]
    got = deltas(list(reversed(rows)), "fiber", "linear")
    assert got == dict(gains=3, losses=4, ties=3, identical_initial_hash=10)
    with pytest.raises(ValueError, match="Unpaired"):
        deltas(rows[:-1], "fiber", "linear")
