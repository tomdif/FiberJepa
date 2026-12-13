"""Per-image clock selection, action divergence and paired event tables."""

import numpy as np
import pytest
import torch

from experiments.tempo.fallback import window
from experiments.tempo.pace_report import OUT, altered, count, summary
from experiments.tempo.pacing import deadline


def test_deadline_switch_does_not_follow_other_camera_rows():
    clock = torch.arange(16).float()[None].expand(3, -1)
    prob = (clock >= torch.tensor([3, 8, 13])[:, None]).float()
    nominal = torch.tensor(7.0)
    torch.testing.assert_close(
        window("low", nominal, prob).flatten(), torch.tensor([7.0, 12.0, 12.0])
    )
    torch.testing.assert_close(
        window("slide", nominal, prob).flatten(), torch.tensor([7.0, 9.0, 12.0])
    )
    for tag in ("low", "middle", "high", "fast", "slide"):
        assert (window(tag, torch.tensor(-4.0), prob) == 1).all()
        assert (window(tag, torch.tensor(43.0), prob) == 14).all()
    assert deadline("recovery16", 16) == 30
    assert deadline("low", 21) == 64
    assert (window("control", torch.tensor(43.0), prob) == 16).all()


def test_first_change_and_differences_on_identical_starts():
    a = np.zeros((3, 40, 2), "f")
    b = a.copy()
    b[[0, 2], [10, 39], 1] = 0.2
    assert list(altered(a, b)) == [11, -1, 40]
    h = count(np.array([-1, 26, 25]), np.array([26, -1, 25]))
    assert h["25"] == dict(solved=1, gain=0, loss=0)
    assert h["26"] == dict(solved=2, gain=1, loss=1)


def test_clock_summary_rejects_a_hold_before_ten_frames():
    rows = (OUT / "attempts.csv").read_text().splitlines()
    values = rows[1].split(",")
    values[-3:-1] = ["16", "24"]
    rows[1] = ",".join(values)
    with pytest.raises(ValueError, match="Early hold"):
        summary("\n".join(rows))
