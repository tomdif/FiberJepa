"""No simulator needed to check target selection and return accounting."""

import numpy as np
import pytest

from experiments.packing import recovery as src
from experiments.packing import recovery_report as report


def test_selector_preserves_official_goal():
    target = np.arange(24, dtype=float).reshape(8, 3) * 0.01
    saved = target.copy()
    allowed = np.array([True, False] * 4)
    view = src.Assigned(object(), target, allowed)
    selector = view.unwrapped.cur_task_info["goal_xyzs"]
    np.testing.assert_array_equal(selector[allowed], saved[allowed])
    assert (np.linalg.norm((selector - saved)[~allowed], axis=-1) > 0.045).all()
    np.testing.assert_array_equal(target, saved)


def test_first_return_can_be_lost():
    start = np.zeros((2, 8, 3))
    post = start.copy()
    post[:, 1, 0] += 0.13
    before = np.ones((2, 8), bool)
    after = before.copy()
    after[:, 1] = False
    data = dict(
        seed=[3, 4],
        start=start,
        pre=start,
        shifted=post,
        post=post,
        chosen=np.ones(2, dtype=int),
        target=start,
        listed=start,
        before=before,
        after=after,
        executed=[4, 1],
        distance=np.array([0.05, 0.04, 0.08, 0.02, 0.11]),
        solved=[True, False],
    )
    a, b = report.record("joint", 1, 1, data, dict(length=[300, 330]))
    assert a["first_return"] == 2 and a["lost_after_return"] and a["placed_at_end"]
    assert b["first_return"] is None and not b["placed_at_end"]
    assert report.totals([a, b])["first_return"]["mean"] == 2
    assert report.wilson(400, 400) == pytest.approx([99.0487706, 100])
