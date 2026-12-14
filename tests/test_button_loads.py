"""Small numerical checks for the independent force audit and matched board resets."""

import numpy as np
import pytest

from experiments.packing import press_force


def test_one_based_contact_time_and_magnitudes():
    x = np.zeros((3, 25))
    x[0, -1] = 1.5
    x[1, 0] = 10.0
    x[2, 7] = 3.5
    got = press_force.summarize(x, np.array([1, 3]))
    assert got == pytest.approx(
        dict(peak_n=10.0, impulse_ns=0.03, contact_ms=6, event_peak_n=2.5, last_n=0.75)
    )
    no_events = press_force.summarize(x, np.array([], int))
    assert no_events["event_peak_n"] == no_events["last_n"] == 0
    assert no_events["peak_n"] == 10


@pytest.mark.parametrize("events", ([0], [2, 2], [3, 1], [4], [1.1]))
def test_bad_event_indices(events):
    with pytest.raises(ValueError):
        press_force.summarize(np.zeros((3, 25)), events)


@pytest.mark.parametrize(
    "force", (np.full((3, 25), -1), np.zeros((3, 24)), np.full((3, 25), np.nan))
)
def test_bad_loads(force):
    with pytest.raises(ValueError):
        press_force.summarize(force, [1])


def test_random_minimum_distances():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from experiments.packing import contact_switch as study
    from experiments.packing import distance
    from fiberjepa import switches

    inv = switches.binary_inverse(distance.oracle())
    patterns = set()
    for t, cost in enumerate(study.COSTS, 1):
        for i in range(10):
            seed = study.seed(42, t, i)
            task = study.task(seed, t)
            x, y = (task[k] for k in ("init_button_states", "goal_button_states"))
            assert x.shape == y.shape == (24,)
            assert switches.parity(x ^ y, inv).sum() == cost
            patterns.add((x.tobytes(), y.tobytes()))
    assert len(patterns) == 50
