import numpy as np
import pytest

from experiments.multimodal.omni_v12_escape_cycle import Recovery, excitation, stuck


@pytest.mark.parametrize("d", [1, 2, 3, 5, 8])
def test_closed_and_equal_energy(d):
    x, y = [excitation(d, 0, m).astype(np.float64).reshape(8, d) for m in ("loop", "undo")]
    assert np.array_equal(x[:4], y[:4])
    assert np.array_equal(x[4:].reshape(2, 2, d)[::-1].reshape(4, d), y[4:])
    for z in (x, y):
        assert np.abs(z).max() <= 1
        np.testing.assert_array_equal(z.sum(0), np.zeros(d))
    if d > 1:

        def area(z):
            w = np.cumsum(z, axis=0).T @ z
            return w - w.T

        assert np.linalg.norm(area(x)) > 0.0001 and np.linalg.norm(area(y)) < 1e-12


def test_stagnation():
    h = ["a", "b", "b", "b", "b"]
    a = np.full((5, 4, 2), 0.25)
    assert stuck(h, a) == (True, True)
    assert stuck(h, a * 0) == (True, False)
    a[1] = 0.0
    assert stuck(list("abcde"), a) == (False, False)
    assert stuck(h, a) == (True, False)
    assert stuck(h, a[:4]) == (False, False)
    a[1] = 0.2501
    assert stuck(list("abcde"), a) == (False, True)


def test_activation_and_cooldown():
    for m in ["loop", "undo"]:
        agent = Recovery(m, 2)
        calls = []

        def policy():
            calls.append(1)
            return np.zeros((4, 2), dtype=np.float32)

        seq = np.stack([agent.block("same", policy) for _ in range(14)])
        assert len(calls) == 10
        for n, j in enumerate([5, 12]):
            assert agent.records[n] == {"step": 4 * j, "image": True, "action": False}
            np.testing.assert_array_equal(seq[j : j + 2], excitation(2, n, m))
        assert not agent.cmds and not agent.images and agent.pending is None
        for j in range(25):
            agent.block(j, lambda: np.full((4, 2), (-1) ** j))
        assert len(agent.records) == 2
