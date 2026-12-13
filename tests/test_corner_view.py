import numpy as np
import pytest

from experiments.tempo.corner_set import clearance
from experiments.tempo.corner_view import COUNT, END, package
from experiments.transfer.design import Body


def test_wall_gaps_and_exact_sweep_grades():
    body = Body(100, 33, 50, 60, 4)
    tasks = np.zeros((COUNT, 2, 5))
    tasks[:, 1, 2:4] = 211.0
    pose = np.zeros((COUNT, END, 3))
    pose[..., :2] = np.array([211.0, 211.0]) - body.com
    pusher = np.full((COUNT, END, 2), 120.0)
    data = dict(
        pose=pose,
        pusher=pusher,
        brake=np.zeros((COUNT, END), bool),
        override=np.zeros((COUNT, END), bool),
        first=np.ones(COUNT),
        hold=np.full(COUNT, 10),
    )
    data["override"][1, 4] = True
    raw, grades = package(tasks, body, data)
    assert grades[1].tolist() == [1, 10, 1, 1]
    assert len(raw) == COUNT * END * 13
    assert raw[COUNT * END * 10 + END + 4] == 5
    gap = np.frombuffer(raw, dtype="<i2", offset=11 * COUNT * END).reshape(COUNT, END)
    np.testing.assert_allclose(gap / 100.0, clearance(body, pose), atol=0.005)
    data["hold"][0] = -1
    with pytest.raises(ValueError, match="First hold"):
        package(tasks, body, data)
