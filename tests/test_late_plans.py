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
