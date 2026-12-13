import numpy as np
import pytest
import torch

from experiments.turns.audit import contrasts, symmetric_first
from experiments.turns.feedback import Calibration, difference
from experiments.turns.forecast import angle, measure
from experiments.turns.geometry import Corrected, divide, gains, guard
from experiments.turns.patience import can_withdraw
from experiments.turns.segments import PILOT, TEST, N, panel, sets
from fiber.orbit.vision import CENTERED


def occupies(boxes, points):
    return np.any(np.all(np.abs(points[:, None] - boxes[None, :, :2]) <= boxes[None, :, 2:], -1), 1)


@pytest.mark.parametrize("mode", [divide, lambda b: divide(b, True), guard])
def test_preserve_rectangle_union(mode):
    before = CENTERED.copy()
    other = mode(before)
    assert np.array_equal(before, CENTERED)
    assert np.array_equal(other[[0, 1, 2, 3, 5]], before[[0, 1, 2, 3, 5]])
    assert np.array_equal(mode(before[:1]), before[:1])
    points = np.indices((191, 191)).reshape(2, -1).T - 95
    for j in (4, 6):
        assert np.array_equal(occupies(other[j], points), occupies(before[j], points))
        assert not np.array_equal(other[j, 0], other[j, 1])


def test_motion_calibration():
    weights = gains(CENTERED)
    assert np.all(weights[[0, 1, 2, 3, 5]] == 1.0)
    assert 1.0 < weights[4, 1] < weights[6, 1]
    assert np.allclose(weights[6], [0.825, 2.25])


def test_gain_keeps_finger_state_and_reuses_tensor():
    class Example:
        response = signs = torch.ones(1)

        def advance(self, x, u, rect):
            y = x.clone()
            y[..., 2:4] = 2
            y[..., 4:6] = torch.tensor([0.0, 1.0])
            return y, None, None

    model = Corrected(Example())
    model.calibration([[1.0, 1.0], [1.0, 1.0]])
    address = model.gain.data_ptr()
    model.calibration([[1.0, 1.0], [0.5, 2.0]])
    assert model.gain.data_ptr() == address
    x = torch.zeros(2, 3, 8)
    x[..., 4] = 1
    new = model.advance(x, None, None)[0]
    assert torch.equal(new[0], Example().advance(x, None, None)[0][0])
    torch.testing.assert_close(new[1, :, 2:6], torch.tensor([1.0, 1.0, -1.0, 0.0]).expand(3, -1))
    assert torch.equal(new[:, 0], model.advance(x[:, 0], None, None)[0])


def test_motion_updates_separate_per_example():
    p = np.ones((2, 2))
    model = Calibration(p)
    pred = np.array([[13, 0, 0.26], [0, 0, 0]])
    q = model.correct(pred, pred * np.array([0.5, 1, 2]))
    assert q[0, 0] < 1 < q[0, 1] and np.all(q[1] == 1.0)
    for _ in range(10):
        q = model.correct(pred, pred * 5000)
    assert q[0, 0] <= 1.25 and q[0, 1] <= 1.46
    assert np.all(Calibration(p).correct(pred, pred) == 1)
    a = np.array([[1.0, 2.0, 0.05 - np.pi]])
    b = np.array([[1.5, 3.0, np.pi - 0.02]])
    np.testing.assert_allclose(difference(a, b), [[-0.5, -1.0, 0.07]])


def test_limit_repeated_withdrawal():
    last = np.array([15, 15, 5, 0, 15])
    single = np.array([1, 1, 1, 1, 0], bool)
    travel = np.array([40, 12, 12, 47, 90])
    assert can_withdraw(20, last, travel, single, False).tolist() == [0, 0, 1, 1, 1]
    assert can_withdraw(20, last, travel, single, True).tolist() == [0, 0, 1, 0, 1]


def test_turns_images_and_orientation():
    c = [
        [False, 11.0, 17.0, np.pi / 2, 0.0],
        [False, 0.0, 0.0, np.pi / 2, 0.0],
        [False, 0.0, 0.0, np.pi, 0.0],
    ]
    assert symmetric_first(c, "square") == 10
    assert symmetric_first(c, "I") == 15
    assert symmetric_first(c, "small_tee") == 0
    first = np.array([[20, 0, 10], [25, 35, 10]])
    report, d = contrasts(first, first[:, ::-1], 20)
    assert report["wins"] == report["losses"] == 1
    assert (d == 0).all()


def test_forecast_reports_wrapped_errors():
    x = np.zeros((1, 3, 8))
    x[0, :, 2] = [0, 0, 3]
    r = np.array([0, 0.0, -0.12])
    x[0, :, 4:6] = np.c_[np.cos(r), np.sin(r)]
    y = np.roll(x, -1, axis=1)
    pred = np.repeat(y[:, :, None, :], 4, axis=2)
    v = measure(x, pred)
    assert v["moving"]["transitions"] == 1
    assert v["all"]["transitions"] == 2
    assert v["moving"]["metrics"]["rim"]["slope"] == 1.0
    np.testing.assert_allclose(angle(x, y), [[0, -0.12, 0.12]])


def test_unused_sources():
    data = panel()
    assert len(sets("practice")) * N == 200
    assert len(sets("reserve")) * N == 1350
    assert not set(sets("practice")).intersection(sets("reserve"))
    for s in data.values():
        assert len(set(row["episode"] for row in s["cases"])) == (PILOT + TEST) * N
