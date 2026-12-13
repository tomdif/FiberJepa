"""Schedules use elapsed time and do not depend on the task."""

import pytest

from experiments.shared.windows import PUSH, ROOM, SIZES, cases
from fiber.second_chance import TRIALS, Schedule


def test_grid_and_reserved_episodes():
    assert len(TRIALS) == 16
    for rule in TRIALS.values():
        assert sum(rule.blocks) == 8
        sequence = [rule.clock(50 + 5 * i) for i in range(24)]
        assert all(k > 0 for k, _, _ in sequence)
        assert [k for k, _, _ in sequence[:8]] == [k for n in rule.blocks for k in range(n, 0, -1)]
        assert [j for k, j, _ in sequence if k == 1] == list(range(3 * len(rule.blocks)))
    assert len(cases(PUSH)) == 834 and len(cases(ROOM)) == 856
    assert sum(SIZES.values()) * 9 == 15210


def test_alternating_draws():
    schedule = Schedule((5, 3))
    assert schedule.clock(50) == (5, 0, False)
    assert schedule.clock(70) == (1, 0, False)
    assert schedule.clock(75) == (3, 1, True)
    assert schedule.clock(90) == (5, 2, False)
    with pytest.raises(ValueError):
        Schedule((0, 2))
    with pytest.raises(ValueError):
        schedule.clock(45)
    with pytest.raises(ValueError):
        schedule.clock(57)


def test_weighted_choice_and_ties():
    from experiments.shared.choose_cycle import select

    data = dict(
        a=dict(points=1095, by90=370, cost=23000),
        b=dict(points=1095, by90=371, cost=26000),
        d=dict(points=1095, by90=371, cost=24000),
        c=dict(points=1095, by90=371, cost=24000),
    )
    assert select(data) == "c"
    data["d"]["points"] += 1
    assert select(data) == "d"


def test_degenerate_and_nondegenerate_intervals():
    import numpy as np

    from experiments.shared.deadline_report import decision

    zero = np.zeros((856, 3))
    ok, upper = decision(zero, 0, -1, np.arange(856))
    assert ok and upper == pytest.approx(100 * (1 - 0.01 ** (1 / 856)))
    assert decision(zero, 0, 0, np.arange(856)) == (False, None)
    assert decision(zero, 0, -1, np.arange(856) % 10) == (False, None)
    assert decision(zero + 1, 1, 0, np.arange(856)) == (True, None)
    assert decision(zero + 1, -1, -1, np.arange(856)) == (False, None)


def test_full_deadline_ledger():
    import csv
    import io

    import numpy as np

    from experiments.shared import deadline_report as analysis

    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(analysis.COLUMNS)
    table = {k: cases(k) for k in SIZES}
    for panel, seed, method in analysis.grid():
        for row in table[panel]:
            w.writerow(
                [
                    panel,
                    method,
                    seed,
                    *(row[k] for k in analysis.IDENTITY),
                    75 if method == "selected" else 90,
                ]
            )
    matrix = analysis.decode(f.getvalue())
    groups = {p: np.array([r["family"] for r in table[p]]) for p in SIZES}
    tests = analysis.comparisons(matrix, groups, 120)
    assert [t["passed"] for t in tests] == [True, False, True, False, True]
    assert [t["pp"] for t in tests] == [100, 0, 0, 0, 100]
    assert tests[2]["equal_cluster_upper_pp"] < 1
