"""Unit tests for the Six-Experiment Plan workstreams (Zero-Leakage, Visual Jacobian, Approach/Brake, B25, AntMaze)."""

from __future__ import annotations

import numpy as np
import torch

from experiments.multimodal.omni_v10_antmaze_local_gait_test import generate_16_periodic_gaits
from experiments.multimodal.omni_v10_clear_true_b25 import paired_bootstrap_ci
from experiments.multimodal.omni_v10_cube_rgb_approach_test import (
    _find_two_diff_peaks,
    fit_visual_jacobian_and_ray_nullspace,
)
from experiments.multimodal.omni_v10_pusht_screened_contact_test import sample_64_approach_brake_candidates


def test_visual_jacobian_recovers_rotated_axes_and_depth_nullspace() -> None:
    """Under an arbitrary 90-deg rotated XY camera projection + active Z depth axis, recover J_2d and v_ray."""
    # True linear map: axis 0 -> +dc, axis 1 -> -dr (90 deg rotation!), axis 2 -> depth (0 in rc, high dmag!), axes 3..4 inert
    true_J = np.array([[0.0, -0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    probe_a, probe_drc, probe_mag = [], [], []
    for k in range(5):
        for sgn in (1.0, -1.0):
            a = np.zeros(5)
            a[k] = 0.7 * sgn
            probe_a.append(a)
            probe_drc.append(true_J @ a)
            probe_mag.append(0.8 if k == 2 else (0.5 if k in (0, 1) else 0.02))
    J_hat, J_pinv, v_ray = fit_visual_jacobian_and_ray_nullspace(np.asarray(probe_a), np.asarray(probe_drc), np.asarray(probe_mag))
    assert np.allclose(J_hat, true_J, atol=0.05)
    # Camera-ray nullspace vector must isolate axis 2 (the visually active depth axis!) with |v_ray[2]| > 0.99!
    assert abs(float(v_ray[2])) > 0.99
    assert np.linalg.norm(J_hat @ v_ray) < 1e-3
    # Pseudoinverse steers desired (dr, dc) cleanly
    a_cmd = J_pinv @ np.array([1.0, 0.0], dtype=np.float32)
    assert a_cmd[1] < -1.0 and abs(a_cmd[0]) < 0.1


def test_find_two_diff_peaks_isolates_start_and_goal_blobs() -> None:
    """Pure visual diff NMS locates both object blobs without color or state."""
    f0 = np.zeros((14, 14, 4), dtype=np.float32)
    fg = np.zeros((14, 14, 4), dtype=np.float32)
    f0[2, 3] = 1.0
    fg[11, 10] = 1.0
    p1, p2 = _find_two_diff_peaks(f0, fg)
    assert float(np.linalg.norm(p1 - p2)) > 0.8


def test_approach_brake_64_preserves_budget_and_settles_tail() -> None:
    """Matched K=64 bank preserves shape/mask and sets active settling hold on final block for indices 16..31."""
    cands = sample_64_approach_brake_candidates(2, 5, 64, torch.device("cpu"), seed=42)
    assert cands.shape == (64, 5, 4, 8)
    assert torch.allclose(cands[:, :, :, 2:], torch.zeros_like(cands[:, :, :, 2:]))
    # Final block (block 4) of all 16 approach-brake sequences (16..31) is exact zero settle!
    assert float(cands[16:32, 4].abs().max().item()) == 0.0


def test_paired_bootstrap_ci_and_antmaze_gaits() -> None:
    """Verify paired bootstrap statistics and AntMaze 16-sequence periodic gait bank invariants."""
    stats = paired_bootstrap_ci([1] * 18 + [0] * 2, [1] * 10 + [0] * 10)
    assert stats["diff_pp"] == 40.0
    assert stats["ci95_lo_pp"] > 0.0
    assert stats["paired_wins"] == 8 and stats["paired_losses"] == 0

    gaits = generate_16_periodic_gaits(96100, steps=100)
    assert gaits.shape == (16, 100, 8)
    assert float(np.abs(gaits[0]).max()) == 0.0
    assert float(np.abs(gaits[1:]).max()) <= 1.0
