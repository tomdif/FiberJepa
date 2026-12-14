"""Mechanical checks for a mirror experiment with a single image controller."""

import numpy as np
import pytest

from experiments.shared import silhouette_cases as drawing
from experiments.shared import silhouette_lock as design
from experiments.shared import silhouette_panels as env
from experiments.shared import silhouette_report as report
from experiments.shared.transcript import FITS, sha


class Rig:
    def __init__(self):
        self.rgb = np.arange(2 * 7 * 3, dtype=np.uint8).reshape((2, 7, 3))
        self.x = []

    def render(self):
        return self.rgb

    def step(self, cmd):
        self.x.append(cmd)
        return None, 0, False, False, {}


def test_mirror_uses_only_image_columns_and_horizontal_requests():
    rig = Rig()
    view = env.Reflected(rig)
    x = view.render()
    np.testing.assert_array_equal(x, rig.rgb[:, ::-1])
    np.testing.assert_array_equal(drawing.mirror(x), rig.rgb)
    assert not np.shares_memory(x, rig.rgb)
    block = np.array([[-0.0, 0.25], [0.25, -0.875], [1.0, 1.0]], dtype=np.float32)
    double = drawing.reflection(drawing.reflection(block))
    assert double.tobytes() == block.tobytes()
    for row in block:
        view.step(row)
    pushed = np.stack(rig.x)
    np.testing.assert_array_equal(pushed, [[0, 0.25], [-0.25, -0.875], [-1.0, 1.0]])
    assert not np.shares_memory(block, pushed)


def test_replay_checks_both_command_spaces():
    x = np.array([[0.25, 0.375], [-0.5, 1]], dtype="<f4")
    applied = drawing.reflection(x.astype("<f8"))
    record = dict(
        row=0,
        episode=0,
        start=0,
        first_hit=2,
        success=True,
        actions=x.tolist(),
        actions_sha256=sha(np.pad(x, ((0, 88), (0, 0))).tobytes()),
        applied_sha256=sha(applied.tobytes()),
    )
    assert env.audit(record, "mirror", 0).tobytes() == applied.tobytes()
    with pytest.raises(ValueError):
        env.audit(record, "corner", 0)
    with pytest.raises(ValueError):
        env.audit(dict(record, actions=applied.tolist()), "mirror", 0)
    with pytest.raises(ValueError):
        env.audit(record, "mirror", 1)


def test_protocol_counts_independent_physical_tasks():
    n = sum(env.COUNTS[p] for p in env.NATIVE + env.CHECKS)
    assert n == 4096
    assert len(set(design.grid())) == 204
    assert sum(env.COUNTS[p] for p, *_ in design.grid()) == design.TOTAL == 125952
    assert env.draw("corner") is env.draw("mirror") is env.draw("tilt_corner")
    assert env.spec("mirror")["sources"] == env.spec("corner")["sources"]
    assert env.spec("mirror")["task"] == "pusht"
    for p in env.PANELS:
        assert env.spec(p)["n"] == env.COUNTS[p]
        assert env.spec(p)["limit"] == env.BUDGET[p]
        assert env.spec(p)["history"] is False
        assert "signed" in design.arms(p) and "v2" in design.arms(p)


def test_intervals_and_fits_remain_paired_within_each_draw():
    tables = {}
    for p, t, k, s in design.grid():
        rows = tables.setdefault((p, t), {})
        values = rows.setdefault(k, np.zeros((env.COUNTS[p], len(FITS)), int))
        values[:, FITS.index(s)] = FITS.index(s) + 1
    tests = list(design.tests())
    assert len(tests) == design.FAMILY == 56
    for t, label, left, right, by, margin in tests:
        a, b, ids = report.comparison_data(label, t, left, right, tables)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(len(a)))
        assert a.shape[1] == 3 and np.all(a == np.array([1, 2, 3]))
        assert by in (25, 50, 90, 210)
        if label.endswith("small"):
            assert len(a) == 1024 and len(ids) == 8
        assert margin == (-2 if label in env.CHECKS else 0)
