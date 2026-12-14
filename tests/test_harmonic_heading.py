"""Offline tests for the four-output readout, scoring coordinates and shared calibration."""

import math

import numpy as np
import pytest
import torch

from experiments.multimodal import harmonic_report as hr
from fiberjepa.harmonics import Heading, lift, read, turn


def test_double_angle_turn_composes_and_decoding_is_equivariant():
    z = torch.randn(30, 4, generator=torch.Generator().manual_seed(776), dtype=torch.float64)
    a, b = math.pi / 4, math.pi / 9
    torch.testing.assert_close(turn(turn(z, a), b), turn(z, a + b))
    torch.testing.assert_close(turn(turn(z, a), a), turn(z, math.pi / 2))
    torch.testing.assert_close(turn(z, a).norm(dim=-1), z.norm(dim=-1))
    for axis in (True, False):
        torch.testing.assert_close(
            read(turn(z, a), axis=axis), turn(lift(read(z, axis=axis)), a)[..., :2]
        )


def test_four_calibrated_points_and_missing_quadrature():
    u = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
    q = lift(u)
    torch.testing.assert_close(q[:, 2], u.new_tensor([1, -1, 1, -1]))
    torch.testing.assert_close(q[:, 3], torch.zeros_like(q[:, 3]))
    halfway = turn(q, math.pi / 4)
    torch.testing.assert_close(halfway[:, 3], q[:, 2])
    torch.testing.assert_close(read(turn(halfway, math.pi / 4)), u.roll(-1, 0))
    torch.testing.assert_close(read(turn(q, math.pi)), -u)
    with pytest.raises(ValueError, match="nonzero"):
        lift(torch.zeros_like(u))


def test_ridge_is_translation_and_scale_invariant_and_has_no_input_routing():
    u = torch.tensor(hr.VECTORS, dtype=torch.float64)
    q = lift(u)
    m = Heading.fit(q, u)
    b = Heading.fit(7 * q + 13, u)
    torch.testing.assert_close(m(q), b(q * 7 + 13))
    torch.testing.assert_close(m.steer(q, 0.0), u)
    torch.testing.assert_close(
        m.steer(q[:, None], hr.ANGLES), u[(np.arange(16)[:, None] + np.arange(16)) % 16]
    )
    with pytest.raises(ValueError, match="Collapsed"):
        Heading.fit(torch.zeros_like(q), u)
    with pytest.raises(ValueError):
        Heading(torch.rand(4, 4), torch.ones(2))


def test_scoring_measures_in_physical_units_and_only_consults_outcomes_after_selection():
    rng = np.random.default_rng(4372)
    v = hr.VECTORS[None, None, :, None, :]
    order = rng.permutation(16)
    scale = np.array([0.7, 5.0])
    fore = hr.VECTORS[order][None] * 40 / scale
    picks = hr.select(v, fore, scale)
    for k in ("median", "angle", "dot"):
        np.testing.assert_array_equal(order[picks[k]].flatten(), np.arange(16))
    w = dict(hit=np.eye(16, dtype=bool)[:, order][None])
    assert hr.circle_hit(w, np.arange(16)[None, None], picks["median"]).all()
    assert not hr.circle_hit(w, np.arange(16)[None, None], picks["normalized_dot"]).all()


def test_median_radius_avoids_short_stalled_path():
    query = np.array([[[[1.0, 0.0]]]])
    programs = np.array([[[1.0, 0.0], [40.0, 1.0], [-40.0, 0.0]]])
    result = hr.select(query, programs, np.ones(2))
    assert int(result["median"].item()) == 1
    assert int(result["angle"].item()) == 0


def test_eligible_door_rotation_is_scored_in_the_right_frame():
    a = np.repeat(np.array([0, 4, 8, 12]), 2)
    sources = np.stack((a, a, (a + 1) % 16), axis=1)
    goals = (sources[..., None] + np.arange(16)) % 16
    headings = hr.old.INDEX
    poses = hr.VECTORS[headings]
    candidates = np.concatenate([poses, poses], axis=0)
    x = hr.VECTORS[goals][..., None, :]
    choices = hr.select(x, np.broadcast_to(candidates, (len(a), 8, 2)), np.ones(2))["median"]
    label = np.array([[0, 1], [2, 3], [2, 3], [0, 1]])
    mask = poses[label] @ candidates.T > 0
    w = dict(state=np.zeros((4, 2)), label=label, hit=np.repeat(mask[:, None], 2, axis=1))
    assert hr.door_hit(w, goals, choices).all()
    assert not hr.door_hit(w, goals, np.roll(choices, 8, axis=2)).any()
