"""Causality, registration and bounded retiming for Cube pickups."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.stride.control import remap
from experiments.stride.lock import FILES, LOCK
from experiments.stride.panel import pick
from experiments.stride.phase import PHASES, phase_plan
from experiments.stride.policies import Fixed
from experiments.stride.sources import DOC, check, digest


def test_onset_is_last_contiguous_grasp_before_lift():
    z = np.zeros(62)
    touch = np.zeros_like(z)
    assert pick(z, touch) is None
    z[38:] = 0.021
    assert pick(z, touch) is None
    touch[14:17] = 1.0
    touch[30:38] = 1.0
    assert pick(z, touch) == 20
    touch[29] = 0.5
    assert pick(z, touch) == 19


def test_remap_preserves_reachable_displacement():
    u = np.random.default_rng(621).uniform(-1, 1, (12, 20, 5)).astype("f")
    assert np.array_equal(remap(u, 20), u)
    for t in (4, 7, 12, 26):
        a = remap(u, t)
        assert a.shape == (12, t, 5) and np.abs(a).max() <= 1
        np.testing.assert_allclose(a[:, :, :4].sum(1), u[:, :, :4].sum(1).clip(-t, t), atol=1e-5)


def test_later_saturation_cannot_shift_grasp():
    rng = np.random.default_rng(440)
    x = rng.uniform(-0.25, 0.25, (6, 20, 5)).astype("f")
    y = x.copy()
    y[:, 10:] = 1
    for setting in PHASES.values():
        u = phase_plan(x, setting)
        v = phase_plan(y, setting)
        a, b, _, d = setting
        assert len(u[0]) == a + b + d
        assert np.array_equal(u[:, : a + d], v[:, : a + d])
        assert np.abs(v).max() <= 1
        np.testing.assert_allclose(u[:, :a, :4].sum(1), x[:, :10, :4].sum(1), atol=2e-6)


def test_fixed_motion_never_reads_test_images():
    p = Fixed(np.arange(150).reshape(30, 5) / 150)
    x = SimpleNamespace(current=[None, None], elapsed_steps=10)
    assert np.array_equal(p(x)[1], p.commands[10:20])


def test_source_identity_and_strict_separation():
    panels = json.loads((DOC / "panels.json").read_text())
    check(panels)
    lock = json.loads(LOCK.read_text())
    assert {p: digest(Path(p)) for p in FILES} == lock["source"]
    panels["reserve"][0]["episode"] = panels["public"][1]["episode"] + 9800
    with pytest.raises(ValueError, match="reused"):
        check(panels)
