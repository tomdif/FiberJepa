"""Simulate unlabelled event cameras, with unshared pixel and button orders."""

import numpy as np
import pytest

from experiments.packing import event_report
from fiberjepa import event_history as history
from fiberjepa import switch_vision as vision
from fiberjepa import switches

EFFECT = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1]], np.uint8)
POSE = np.array([[0.1, 0.1, 0.12, 0.5], [0.2, 0.1, 0.12, 0.3], [0.2, 0.2, 0.12, 0.4]])


def render(bits, permutation):
    colors = np.array([[255, 10, 20], [10, 20, 240]], np.uint8)
    x = colors[bits[..., permutation].astype(int)]
    return np.stack([x, x], axis=-3)[..., None, :, :]


def learn(seed, order):
    rng = np.random.default_rng(seed)
    acts = rng.integers(0, 3, 256)
    active = np.bitwise_xor.accumulate(EFFECT[acts], axis=0)
    bits = np.stack([np.vstack([np.zeros(3, np.uint8), active[:-1]]), active], axis=1)
    x = render(bits, order)
    poses = POSE[acts] + rng.normal(scale=0.0003, size=(len(acts), 4))
    m, stats = vision.fit(x, poses, np.ones(len(acts) - 1, bool), 3)
    ids = vision.correspondence(POSE, m.pose)
    np.testing.assert_array_equal(ids[acts], stats["assignments"])
    assert stats["seen"].min() > 40
    return m, ids


def test_two_independently_permuted_views():
    first, aa = learn(1, [1, 0, 2])
    second, bb = learn(7, [2, 1, 0])
    perm = vision.correspondence(first.pose, second.pose)
    np.testing.assert_array_equal(perm[aa], bb)
    # Every pair of boards, whether seen during training or not.
    all_states = np.arange(8)[:, None] >> np.arange(3) & 1
    x, seen = first.encode(render(all_states, [1, 0, 2]))
    y, other = second.encode(render(all_states, [2, 1, 0]))
    assert seen.all() and other.all()
    delta = vision.plan(x[:, None], y[None], perm)
    np.testing.assert_array_equal(
        switches.parity(delta[..., aa], EFFECT), all_states[:, None] ^ all_states[None]
    )
    with pytest.raises(ValueError):
        vision.plan(x, y, np.array([0, 0, 1]))


def test_no_future_or_cross_episode_evidence():
    m, aa = learn(12, [1, 0, 2])
    actions = aa[[0, 1, 2, 0]]
    same = np.array([True, False, True])
    v = np.zeros((4, 2, 3))
    v[0, 0] = [1, -3, 4]
    codes, z = history.track(m, v, actions, same)
    assert not z[2:].any()
    np.testing.assert_array_equal(codes[0, 1], codes[1, 0])
    np.testing.assert_array_equal(codes[0, 0] ^ codes[0, 1], np.eye(3)[actions[0]])
    assert (codes[1, 1] != history.track(m, v, actions, same, "single")[0][1, 1]).any()
    v[1, 1] = [-40, 2, 4]
    v[2:] = -10
    _, fresh = history.track(m, v, actions, same)
    np.testing.assert_array_equal(z[:1], fresh[:1])
    np.testing.assert_array_equal(z[1, 0], fresh[1, 0])
    np.testing.assert_array_equal(vision.adjacent(v, same)[1, 1], v[1, 1])
    with pytest.raises(ValueError):
        history.track(m, v, actions, same.astype(int))
    with pytest.raises(ValueError):
        history.track(m, v, actions, same, "unknown")


def test_exact_set_is_stricter_than_valid_first_move():
    target = np.zeros((4, 24), bool)
    target[1:, :4] = True
    guesses = target.copy()
    guesses[2, 3] = False
    guesses[3, :4] = False
    guesses[3, 4:8] = True
    scores = event_report.outcomes(target, guesses)
    assert scores["exact"].tolist() == [True, True, False, False]
    assert scores["first"].tolist() == [True, True, True, False]
    assert scores["length"].tolist() == [True, True, False, True]
    assert scores["error"].tolist() == [0, 0, 1, 8]


def test_degenerate_sensor_rejected():
    with pytest.raises(ValueError, match="distinct"):
        vision.location_groups(np.ones((4, 2)), 3)
    with pytest.raises(ValueError, match="mutual"):
        vision.correspondence(POSE, POSE * 0)
    with pytest.raises(ValueError, match="independent"):
        vision.pool(np.zeros((32, 12)), 3)
    with pytest.raises(ValueError, match="unsigned"):
        vision.color(np.zeros((3, 4, 3)))


def test_color_and_uncertainty():
    from fiberjepa import switch_readout as read

    pixels = np.array([[203, 242, 255], [175, 20, 15], [40, 80, 130], [255, 255, 255]], np.uint8)
    # A pale blue occluder can pass the two-color test.
    assert vision.color(pixels).tolist() == [-1, 1, -1, 0]
    assert read.primary(pixels).tolist() == [0, 1, -1, 0]
    with pytest.raises(ValueError):
        read.primary(pixels.astype(float))
    a, aa = learn(11, [0, 2, 1])
    b, bb = learn(40, [1, 2, 0])
    perm = vision.correspondence(a.pose, b.pose)
    np.testing.assert_array_equal(perm[aa], bb)
    matrix = np.array(np.meshgrid(*([[-2, 0, 3]] * 3))).reshape(3, -1).T
    x, y = matrix[:, None, :], matrix[None, :, :]
    estimate, must, whole = read.common_actions(a, b, x, y, perm)
    for i, u in enumerate(matrix):
        for j, v in enumerate(matrix):
            opts = []
            for w in np.arange(8)[:, None] >> np.arange(3) & 1:
                if (w[u != 0] != (u < 0)[u != 0]).any():
                    continue
                for q in np.arange(8)[:, None] >> np.arange(3) & 1:
                    if (q[v != 0] != (v < 0)[v != 0]).any():
                        continue
                    opts.append(switches.parity(w, a.inverse) ^ switches.parity(q, b.inverse)[perm])
            answers = np.unique(opts, axis=0)
            assert whole[i, j] == (len(answers) == 1)
            np.testing.assert_array_equal(must[i, j], answers.all(0))
            assert (estimate[i, j] == answers).all(1).any()
    with pytest.raises(ValueError):
        read.uncertainty(a, np.array([1, np.inf, 1]))
