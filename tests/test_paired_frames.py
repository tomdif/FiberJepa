"""Make the observation boundary of the matched-prefix check explicit."""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from experiments.shared.paired_frames import Common, compare


@dataclass
class Input:
    current: np.ndarray
    history: np.ndarray
    goal: np.ndarray
    replan: bool


class Echo:
    def recurrent(self, obs, memory):
        return obs.current, memory


def test_observations_replaced_through_decision_35_only():
    current = np.zeros((2, 224, 224, 3), dtype=np.uint8)
    view = Input(current, np.zeros((2, 5, 2), np.float32), current.copy(), True)
    observer = Common(Echo())
    observer.recurrent(view, [(35,), (35,)])
    other = Common(Echo(), observer)
    changed = current.copy()
    changed[1, 8, 1] = [255, 0, 1]
    diverged = replace(view, current=changed)
    result, _ = other.recurrent(diverged, [(35,), (35,)])
    assert np.array_equal(result, current)
    row = other.diagnostics[0]["frames"][1]
    assert row["first"] != row["second"] and row["peak"] == 255
    assert row["pixels"] == 1 and row["total"] == 256
    result, _ = other.recurrent(diverged, [(40,), (40,)])
    assert np.array_equal(result, changed)
    invalid = Common(Echo(), observer)
    with pytest.raises(ValueError, match="Earlier input"):
        invalid.recurrent(replace(diverged, history=view.history + 1), [(35,), (35,)])


def test_identical_first_35_only():
    a = dict(episode=1, row=14, start=0, first_hit=0, actions=np.zeros((50, 2), np.float32))
    b = dict(a, actions=a["actions"].copy())
    assert compare([a, b]) == 0
    b["actions"][35, 1] = 0.5
    assert compare([a, b]) == 36
    b["actions"][34, 1] = 0.1
    with pytest.raises(ValueError, match="Early command"):
        compare([a, b])
