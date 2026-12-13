"""Hindsight checks require every move in a hold, even at extended budgets."""

import numpy as np
import pytest
import torch

from experiments.tempo.boundary import START, stop, tangent
from experiments.tempo.boundary_report import BUDGETS, LAST, audit_trace, closest, movement
from experiments.transfer.design import Body


def test_least_squares_uses_an_inward_difference_at_the_action_limit():
    class Fake:
        def rollout(self, *args, final):
            assert final
            u = args[-1]
            y = u.sum(1)
            return None, None, torch.cat((y * 20, y[:, :1] * 0.0), 1)

        def center_pose(self, q):
            return q

    u = torch.full((2, 4, START, 2), 1.0)
    u[1] *= -1
    g = torch.zeros(2, 3)
    v = tangent(Fake(), (), g, u, 0)
    assert torch.isfinite(v).all() and v.abs().max() <= 1
    assert (v.sum(2).norm(dim=-1).amin(1) < 1).all()
    assert stop(u).shape == (2, 4, 25, 2)


def test_replays_cannot_skip_failed_budgets_or_claim_a_partial_hold():
    body = Body(100, 33, 50, 60, 0)
    cases = np.zeros((1, 2, 5))
    cases[0, 1, 2:4] = [170, 255]
    pose = np.zeros((1, len(BUDGETS), LAST, 3))
    pose[0, 0, :25, :2] = cases[0, 1, 2:4] - body.com
    pose[0, 0, :16, 0] += 30
    pose[0, 1, :26, :2] = cases[0, 1, 2:4] - body.com
    pose[0, 1, :16, 0] += 30
    shapes = pose.shape[:2]
    rec = dict(
        pose=pose,
        actions=np.zeros((*pose.shape[:-1], 2)),
        tried=np.zeros(shapes, bool),
        prior=np.zeros(1, bool),
        first=np.full(shapes, -1),
        hold=np.full(shapes, -1),
    )
    rec["tried"][0, :2] = True
    rec["first"][0, :2] = 17
    rec["hold"][0, 1] = 26
    assert closest(cases, body, pose[:, 0, :25])[0] == pytest.approx(1.5)
    assert movement(cases, body, pose[:, 0, :25])[0] == 1
    assert audit_trace(body, cases, rec)[1][0] == 26
    rec["hold"][0, 0] = 25
    with pytest.raises(ValueError):
        audit_trace(body, cases, rec)
    rec["hold"][0, 0] = -1
    rec["tried"][0, 1] = False
    with pytest.raises(ValueError):
        audit_trace(body, cases, rec)
