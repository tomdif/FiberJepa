import numpy as np
import pytest

from experiments.paarbench.maze_audit import (
    BASELINES,
    OUT,
    SHIFTS,
    events,
    paired,
    read,
)


def test_checkpoints_in_maze_reference():
    records = events((OUT / "reference.csv").read_text(), BASELINES)
    reference = read(OUT / "reference.json")
    assert len(reference["targets"]) == 8
    for tag, panels in records.items():
        for panel, v in panels.items():
            assert (v > 0).sum() == reference["identity"][tag + "/" + panel]["hits"]
    assert [(records["frozen"][p] > 0).sum() for p in SHIFTS] == [112, 85]
    assert [(records["adajepa_v2"][p] > 0).sum() for p in SHIFTS] == [116, 111]


def test_maze_dynamics_are_always_resampled_in_pairs():
    a = np.zeros((2, 150))
    a[0, 75:] = 10
    a[1, :75] = 45
    b = a[::-1]
    s = paired(a, b)
    assert s["ci95_pp"] == [0.0, 0.0]
    assert s["wins"] == s["losses"] == 150
    assert s["units"] == 150
    assert paired(a, 0 * a)["ci95_pp"] == [50.0, 50.0]
    with pytest.raises(ValueError, match="dimensions"):
        paired(a.T, b.T)
