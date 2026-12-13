"""Exact one-step and full-path agreement on the coupled actuator panel."""

import numpy as np

from experiments.shared.combined_map import apply, inverse, matrix


def test_coupled_inputs_are_reproducible_and_reachable():
    rng = np.random.default_rng(99923)
    u = rng.uniform(-1, 1, (25, 2)).astype(np.float32)
    u[:4] = [[-1, -1], [-1, 1], [1, -1], [1, 1]]
    assert np.array_equal(apply(u, None), u)
    modes = set()
    for phase in range(4):
        modes.add(matrix(phase).tobytes())
        moves = apply(u, phase)
        assert np.max(np.abs(moves)) <= 1
        assert np.array_equal(moves, np.stack([apply(x, phase) for x in u]))
        assert np.array_equal(moves, np.clip(u.astype(float) @ matrix(phase), -1, 1))
        req, effective = inverse(dict(path=u.tolist()), phase)
        assert np.max(np.abs(req)) < 1
        assert np.array_equal(effective, apply(req, phase))
        assert np.allclose(effective, u, atol=6e-8, rtol=0)
    assert len(modes) == 4
