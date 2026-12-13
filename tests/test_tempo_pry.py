import numpy as np
import pytest

from experiments.tempo.pry import BASE, LAYOUT, H, N, alternatives, locate


def test_original_and_axis_symmetries():
    u = np.array([[1.0, -0.5], [-0.5, 1.0], [-1.0, 0.5], [0.5, -1.0]], dtype="f")
    a = alternatives(u)
    assert a.shape == (len(u), N, H, 2)
    assert (a[:, BASE] == u[:, None]).all() and np.max(np.abs(a)) <= 1
    assert np.array_equal(a[0, ..., ::-1], a[1]) and np.array_equal(a[2:], -a[:2])
    b = a.reshape(len(u), *LAYOUT, H, 2)
    assert (b[:, 1, ..., 1:, :] == u[:, None, None, None]).all()
    assert (b[:, 3, ..., :2, :] == u[:, None, None, None]).all()
    with pytest.raises(ValueError, match="Not a pry"):
        alternatives(np.ones_like(u))


def test_only_first_forced_pry_has_a_fork():
    a = np.zeros((3, 8, 2))
    a[0, 2:] = [1, -0.5]
    a[1, 5:] = [0.5, -1]
    active = np.ones((3, 8), bool)
    active[0, :3] = False
    row, t = locate(dict(actions=a, override=active))
    assert row.tolist() == [0, 1] and t.tolist() == [3, 5]


def test_slide_actions_respect_orientation_and_include_repetition():
    from experiments.tempo import slide_fork

    u = np.array([[-1, 0.125], [0.125, -1], [1, -0.125]], dtype="f")
    a = slide_fork.alternatives(u)
    assert a.shape == (len(u), slide_fork.N, slide_fork.H, 2)
    assert (a[:, slide_fork.BASE] == u[:, None]).all() and np.max(np.abs(a)) <= 1.0
    assert np.array_equal(a[0, ..., ::-1], a[1]) and np.array_equal(a[2], -a[0])
    assert np.array_equal(a[:, 0], a[:, len(slide_fork.FORCE) * len(slide_fork.SPEED)])
