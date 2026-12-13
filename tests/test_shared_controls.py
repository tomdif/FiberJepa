"""Unit tests for the controls and the preselected, equally sampled starts."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.shared.controls import (
    INTERNAL,
    SETTINGS,
    Clipped,
    Passage,
    bounded,
    model_file,
    planner,
    tracker,
)
from experiments.shared.sampling import DIR, DRAWS, cube, draws, parse
from experiments.shared.transcript import read
from fiber.shared.policy import PRIMARY


def test_sources_and_hard_panels():
    panels = draws()
    assert sum(map(len, panels.values())) == 5376
    frames = [(row["current"], row["goal"]) for panel in panels.values() for row in panel]
    assert len(set(frames)) == len(frames) and all(a != b for a, b in frames)
    assert len({a["family"] for a in panels["reserve_pusht"]}) == 33
    assert sum(a["seen"] == "training" for a in panels["later"]) == 12
    changed = DRAWS.read_text().splitlines()
    changed[17] = changed[16]
    with pytest.raises(ValueError, match="order"):
        parse("\n".join(changed))


def test_lift_selection_respects_episodes_and_height():
    n = 12
    ep = SimpleNamespace(
        ep=np.repeat(np.arange(n), 50),
        left=np.tile(np.arange(49, -1, -1), n),
        lengths=np.full(n, 50),
        offsets=np.arange(n) * 50,
    )
    z = np.tile(np.r_[np.full(25, 0.02), np.full(25, 0.15)], n)
    eligible = np.arange(n) >= 3
    a = cube(ep, eligible, z, 4)
    assert np.array_equal(a, cube(ep, eligible, z, 4))
    assert len(set(ep.ep[a])) == 8 and eligible[ep.ep[a]].all()
    assert np.array_equal(ep.ep[a], ep.ep[a + 25])
    assert np.all(z[a[4:]] <= 0.025) and np.all(z[a[4:] + 25] >= 0.10)
    with pytest.raises(ValueError):
        cube(ep, eligible, np.zeros_like(z), 4)


def test_controls_use_same_budget_and_corresponding_weights():
    assert set(INTERNAL) == set(SETTINGS) | {"paths", "simple"}
    assert {r.total() for r in SETTINGS.values()} == {225}
    assert SETTINGS["smooth"] == replace(PRIMARY, via=0, approach=0, bends=64)
    assert SETTINGS["no_motion"] == replace(PRIMARY, effect=0.0)
    assert {model_file(k, 42) for k in ("shared", "clip", "no_late", "smooth", "no_motion")} == {
        model_file("shared", 42)
    }
    assert {model_file(k, 42).name for k in SETTINGS} == {
        f"tracker_shared_{g}_42_{l}.pt" for g in ("actions", "full") for l in ("velocity", "local")
    }


@torch.inference_mode()
def test_projection_control_is_scoped_and_uses_identical_proposals():
    for method in ("candidates", "bank", "decide"):
        ref = getattr(Passage, method)
        control = getattr(Clipped, method)
        assert ref.__code__ is control.__code__
        assert ref.__globals__["project"] is planner.project
        assert control.__globals__["project"] is bounded
    count = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3281)
            net = tracker.Tracker(read(DIR.parent / "palette.json")["centers"], flow=False).eval()
            a, b = Passage(net, "cpu", PRIMARY), Clipped(net, "cpu", PRIMARY)
            im = torch.randint(0, 256, (2, 112, 112, 3), dtype=torch.uint8)
            view = net.lens.read(im, im.flip(1))
            empty = torch.empty(2, 0)
            u = torch.rand(2, 25, 5) * 2 - 1
            u[:, :, 0] = 1
            standard = a.bank(empty, empty, empty, view, u, -u)
            relaxed = b.bank(empty, empty, empty, view, u, -u)
            assert standard.shape == relaxed.shape == (2, 129, 25, 5)
            assert relaxed.abs().max() <= 1
            assert torch.equal(standard[:, 0], relaxed[:, 0])
            assert torch.equal(relaxed[:, 1], -u)
            assert torch.all(standard[:, :, :, 0] > 0.9999)
            assert (relaxed.sum(2) - u[:, None].sum(2)).abs().max() >= 49
            assert torch.equal(standard, a.bank(empty, empty, empty, view, u, -u))
    finally:
        torch.set_num_threads(count)
