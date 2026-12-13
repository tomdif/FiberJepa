import numpy as np
import pytest

from experiments.shared.families import RESULT, describe, families, read, verify


def test_family_overlap_is_not_episode_overlap():
    x = np.array([[0.0, 1.0], [-0.0, 1.0], [0.0, 1.00001], [0.0, 2.0]])
    group, counts = families(x)
    assert sorted(counts.tolist()) == [1, 1, 2]
    panel = describe(group, [0], [1, 1, 2, 3])
    assert panel["draws"] == 4
    assert panel["episodes"] == panel["families"] == 3
    assert panel["draws_in_training"] == 0
    assert panel["draws_with_training_reset"] == panel["families_outside_training"] == 2
    with pytest.raises(ValueError):
        families(np.array([[0.0, np.nan]]))


def test_report():
    raw = read(RESULT)
    verify(raw)
    push = raw["pusht"]
    assert push["public"]["draws_with_training_reset"] == 60
    assert push["reserved"]["draws_with_training_reset"] == 64
    extra = push["other"]["extra_against_training_and_development"]
    assert extra["draws"] - extra["draws_with_training_reset"] == 320
    assert extra["families_outside_training"] == 23
    push["reserved"]["draws_in_training"] = 1
    with pytest.raises(ValueError):
        verify(raw)
