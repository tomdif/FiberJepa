"""Exercise the paired protocols on synthetic outcomes and actual command tensors."""

import numpy as np
import pytest
import torch

from experiments.shared import outline_methods, reversal_methods, v2_lock, v2_panels, v2_report
from experiments.shared.transcript import FITS, sha
from fiber import swept
from fiber.shared import planner
from fiber.shared.passage import Passage


def test_complete_grid_and_contrast_directions():
    for name, n in [("outlines", 246), ("reversal", 102)]:
        jobs = list(v2_lock.grid(name))
        assert len(set(jobs)) == len(jobs) == n
        assert sum(v2_panels.COUNTS[p] for p, t, k, s in jobs) == v2_lock.TOTAL[name]
        for winner in ("ordinary", "discount"):
            contrasts = list(v2_lock.tests(name, winner))
            assert len(contrasts) == len({tuple(q) for q in contrasts}) == v2_lock.FAMILY[name]
            for t, label, a, b, by, margin in contrasts:
                assert margin in (-2, 0)
                sources = {
                    "novel": ("short", "corner"),
                    "tilt_novel": ("tilt_short", "tilt_corner"),
                    "common": ("shift",),
                }.get(label, (label,))
                for p in sources:
                    assert a != b and by <= v2_panels.BUDGET[p]
                    for s in FITS:
                        assert (p, t, a, s) in jobs and (p, t, b, s) in jobs
    assert reversal_methods.selected("ordinary") == "both"
    assert reversal_methods.selected("recent") == "recent"


def test_common_survivor_ratio_keeps_three_fits_and_early_stops():
    left = np.tile([[31, 49, 60], [67, 64, 0], [0, 0, 0], [50, 51, 0]], (24, 1))
    right = np.tile([[31, 49, 0], [67, 0, 0], [0, 0, 0], [50, 0, 68]], (24, 1))
    blocks = [np.arange(i, len(left), 4) for i in range(4)]

    def calc(a, b):
        return v2_report.surviving(a, b, 10, blocks, np.random.default_rng(5), 12, 1000)

    result = calc(left, right)
    assert result["attempts"] == 9 * 24 and result["same_history"] == 50
    assert result["wins"] == 3 * 24 and result["losses"] == 24
    assert result["first_solved"] == 4 * 24 and result["second_solved"] == 2 * 24
    assert result["adjusted"] == [round(200 / 9, 7)] * 2
    bad = left.copy()
    bad[0, 1] = 48
    with pytest.raises(ValueError):
        calc(bad, right)
    with pytest.raises(ValueError):
        calc(np.ones_like(left), np.ones_like(right))


def test_partial_prefix_and_command_corruption(monkeypatch):
    monkeypatch.setattr(v2_panels, "identity", lambda p, i: (2 * i, i, 0, "turn"))
    a = np.array([[0.2, 0.5], [-0.3, 0.625]], dtype="<f4")
    x = np.pad(a, ((0, 88), (0, 0)))
    r = dict(
        first_hit=2,
        success=True,
        actions=a.tolist(),
        row=2,
        episode=1,
        start=0,
        actions_sha256=sha(x.tobytes()),
        applied_sha256=sha(a.astype("<f8").tobytes()),
    )
    assert np.array_equal(v2_panels.audit(r, "standard", 1), a)
    for alteration in [
        dict(first_hit=1),
        dict(episode=0),
        dict(success=False),
        dict(actions_sha256=""),
        dict(applied_sha256=""),
        dict(actions=[[0.2, 0.5], [-0.3, 0.625]]),
    ]:
        with pytest.raises(ValueError):
            v2_panels.audit(dict(r, **alteration), "standard", 1)
    with pytest.raises(ValueError):
        v2_panels.audit(r, "rotation", 1)


def test_removing_projection_does_not_mutate_main_model():
    # The private binding approaches the same tensors without enforcing their sum.
    clipped = outline_methods.substitution(Passage.candidates, outline_methods.bounded)
    raw = torch.tensor([[[[1.2, 0.3], [0.5, -0.8], [0.7, -1.3]]]])
    total = torch.zeros((1, 1, 1, 2))
    normal = Passage.candidates.__globals__["project"]
    other = clipped.__globals__["project"]
    assert normal is planner.project is swept.sweep.__globals__["project"]
    assert torch.allclose(normal(raw, total).sum(-2, keepdim=True), total, atol=2e-6)
    assert torch.equal(other(raw, total), raw.clamp(-1, 1))
    assert other(raw, total).sum(-2).abs().max() > 1
