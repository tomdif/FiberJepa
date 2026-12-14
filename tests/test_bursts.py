"""Check the sparse observation boundary with no simulator or training files."""

import numpy as np

from experiments.packing import chunk, chunk_study, impulse
from experiments.packing import protocol as p


def test_gain_advance_in_decimetres():
    x = np.zeros(37)
    x[15] = 1
    x[17] = 0.5
    y = chunk.advance(x, np.array([0.1, -0.2, 0.3, np.pi / 2]))
    np.testing.assert_allclose(y[12:19], [0.1, -0.2, 0.3, 0, 1, 0.5, 0], atol=1e-12)
    np.testing.assert_allclose(x[12:19], [0, 0, 0, 1, 0, 0.5, 0])


def test_key_only_follows_selected_cube():
    x = np.zeros(19 + 9 * 3)
    x[19:].reshape(3, -1)[1] = [1, 2, 3, 0, 0, 0, 0, 1, 0]
    a = chunk.body(x, 1)
    x[-9:] = 4
    np.testing.assert_array_equal(chunk.body(x, 1), a)
    np.testing.assert_array_equal(a[19:], [1, 2, 3, 1, 0])


def test_stop_in_middle_of_last_proposal(monkeypatch):
    x = np.zeros(37)
    g = np.zeros((2, 3))
    calls = []

    class Stub:
        def reset(self):
            self.ctrl = self
            self.log = [
                dict(step=0, block=0, temporary=False, source=[0] * 3, dest=[1] * 3, yaw=0, leave=0)
            ]

        def __call__(self, x, goal):
            calls.append(x[12])
            actions = np.zeros((8, 5), np.float32)
            actions[:, 0] = np.arange(8) * 0.1
            return (
                actions,
                np.ones((8, 2), np.uint8),
                np.zeros(8, int),
                np.zeros((8, 7), np.float32),
            )

    def step(obs, act):
        n = obs.copy()
        n[12] += 1
        obs[:] = n
        return n, n[12] == 11, n[12] == 11

    monkeypatch.setattr(p, "reset", lambda env, *args: (env.copy(), g.copy()))
    monkeypatch.setattr(p, "step", step)
    d = chunk.episode(x, 2, 42, 1, 4, "development", Stub())
    assert calls == [0, 8]
    assert d["length"] == 11 and len(d["actions"]) == 11
    assert d["chunks"].shape == (2, 8, 5)
    assert d["queries"] == 2
    np.testing.assert_array_equal(d["inputs"][:, 12], [0, 8])


def test_reproduction_plan():
    assert impulse.load().shape == (21, 4)
    assert len(chunk_study.verify()) == 64
    assert (
        chunk_study.spec()["resets"]
        == "350d72091770a9bd086e15668ec0cb2be953ec3cb120fa17f116d926b3e471be"
    )
