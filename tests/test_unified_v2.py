"""Check the observation boundary and guard against accidental mixed fits."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.shared.combined_stream import frames
from experiments.shared.outline_camera import Camera, draw, matrix
from experiments.shared.outline_cases import accepted
from experiments.shared.v2_fit import path
from fiber import duration, registration, unified_v2
from fiber.contour.board import SIGNS, estimate, project


class Echo:
    meta = {}
    step = 5
    device = "cpu"

    def recurrent(self, obs, memory):
        self.last = obs
        return np.zeros((len(memory), 5, 2), np.float32), [
            1 if v is None else v + 1 for v in memory
        ]


def test_camera_registration_uses_only_visual_edges():
    rgb = frames()[1]
    assert registration.grid(rgb) is None
    assert registration.grid(np.zeros_like(rgb)) is None
    assert registration.grid(rgb[::2, ::2]) is None
    for k in range(3):
        for j in range(4):
            for i in range(2):
                spec = draw(k, j, i, pilot=True)
                moved = Camera(spec)(rgb)
                recovered, ok = estimate(moved)
                error = project(recovered, SIGNS) - project(matrix(spec), SIGNS)
                assert ok and np.linalg.norm(error, axis=1).max() * 112 < 0.6
                grid = registration.grid(moved)
                assert grid.shape == (224, 224, 2) and grid.dtype == np.float32
                fixed = registration.transform(moved, grid)
                assert np.abs(fixed.astype(float) - rgb).mean() < 2.5
                assert np.abs(moved.astype(float) - rgb).mean() > 3


def test_registration_is_stream_local_and_passthrough_is_exact():
    raw, goal = frames()
    camera = Camera(draw(2, 2, 3, pilot=True))
    source = Echo()
    who = registration.Registered(source)
    obs = SimpleNamespace(
        current=np.stack([raw, camera(raw)]),
        goal=np.stack([goal, camera(goal)]),
        history=np.zeros((2, 5, 2), np.float32),
        replan=False,
    )
    snapshot = obs.current.copy()
    _, state = who.recurrent(obs, [None, None])
    assert state[0].mapping is None and state[1].mapping is not None
    assert np.array_equal(obs.current, snapshot) and np.array_equal(source.last.current[0], raw)
    assert source.last.history is obs.history
    # Shrinking batches keep the map of the surviving stream.
    obs = SimpleNamespace(
        current=obs.current[1:], goal=obs.goal[1:], history=obs.history[1:], replan=True
    )
    _, tail = who.recurrent(obs, state[1:])
    assert tail[0].inner == 2 and tail[0].mapping is state[1].mapping
    assert np.array_equal(
        source.last.current[0], registration.transform(camera(raw), state[1].mapping)
    )
    with pytest.raises(ValueError):
        who.recurrent(obs, [None])
    with pytest.raises(ValueError):
        registration.transform(raw[:100], state[1].mapping)


def test_fresh_shape_thresholds_and_pose_signs():
    initial = np.array([30, 120, 220, 235, 0, 0, 0], float)
    target = initial.copy()
    target[4] = np.pi * 0.55
    for k in ("short", "corner"):
        assert accepted(k, "turn_return", initial, target)
        assert not accepted(k, "turn", initial, target)
    assert not accepted("standard", "turn_return", initial, target)
    target[4] = -np.pi * 0.9
    assert accepted("standard", "turn_return", initial, target)
    target[4] = 0
    target[2] += 116
    assert accepted("standard", "translate_return", initial, target)
    assert not accepted("standard", "translate", initial, target)


def test_joint_recipe_rejects_wrong_seed_or_wrong_component():
    spec = dict(
        version=2,
        seed=0,
        contact="restart_extra",
        proposal="finish",
        duration=dict(duration.CONDITION),
        estimator="ordinary",
    )
    obj = dict(
        v2_spec=spec,
        seed=0,
        step=62095,
        steps=62096,
        stages=dict(primary=32000, attention=6000, motion=20000, rollout=4096),
        prior_spec=dict(seed=0, steps=18000, intervention=dict(mode="finish")),
        calibration=dict(seed=0),
        rollout_spec=dict(mode="restart_extra", seed=0, updates=4096, parameters=102500),
        source={"shared_full_0.pt": "a", "local_0.pt": "b"},
    )
    assert unified_v2.validate(obj) == spec
    for change in (
        dict(seed=42),
        dict(steps=58000),
        dict(calibration=dict(seed=42)),
        dict(v2_spec=dict(spec, estimator="other")),
        dict(rollout_spec=dict(obj["rollout_spec"], mode="carry_extra")),
        dict(prior_spec=dict(obj["prior_spec"], seed=42)),
    ):
        with pytest.raises(ValueError):
            unified_v2.validate(dict(obj, **change))
    with pytest.raises(ValueError):
        unified_v2.controller("missing.pt", interval=5.0)


@pytest.mark.skipif(not path(0).exists(), reason="Download unified-v2-models for this test")
def test_one_checkpoint_both_intervals():
    raw, goal = frames()
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        for step in (5, 10):
            who = unified_v2.controller(path(0), interval=step)
            assert who.meta["parameters"] == 3588993 and who.meta["forecasts"] == 641
            current = unified_v2.Session(who, goal, 2)
            a = current.advance(raw)
            b = current.advance(np.roll(raw, 2, 0))
            assert a.shape == b.shape == (step, 2) and a.dtype == np.float32
            assert np.array_equal(a, unified_v2.Session(who, goal, 2).advance(raw))
    finally:
        torch.set_num_threads(before)
