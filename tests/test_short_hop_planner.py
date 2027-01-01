"""Unit tests for Short-Hop Latent Graph + Closed-Form Slow-Feature Metric (`arXiv:2612.11606` & `2612.22322`)."""

from __future__ import annotations

import torch

from fiberjepa.short_hop_planner import (
    ShortHopLatentGraph,
    SlowFeatureMetric,
    compute_short_hop_plan_cost,
    pool_spatial_summary,
)


def _make_synthetic_patch_trajectories(seed: int = 0) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Create two trajectories sharing a crossing midpoint in slow coordinates (plus fast high-freq noise!).

    Trajectory 0 moves along slow x in [-1, 0], y = 0.
    Trajectory 1 moves along slow x = 0, y in [0, 1].
    Crossing happens at (x=0, y=0) — enabling cross-trajectory stitching from (-1, 0) to (0, 1)!
    Fast dimensions carry large-amplitude high-frequency jitter to verify SFA filters them out!
    """
    g = torch.Generator().manual_seed(seed)
    basis_x = torch.randn(256, 256, generator=g) * 0.5
    basis_y = torch.randn(256, 256, generator=g) * 0.5
    basis_fast = torch.randn(256, 256, generator=g) * 0.8

    t0_list, t1_list = [], []
    for k in range(16):
        x = -1.0 + k / 15.0  # -1 -> 0
        noise_amp = 1.0 if (k % 2 == 0) else -1.0
        p = x * basis_x + noise_amp * basis_fast + 0.02 * torch.randn(256, 256, generator=g)
        t0_list.append(p)
    for k in range(16):
        y = k / 15.0  # 0 -> 1
        noise_amp = 1.0 if (k % 2 == 1) else -1.0
        p = y * basis_y + noise_amp * basis_fast + 0.02 * torch.randn(256, 256, generator=g)
        t1_list.append(p)

    tr0 = torch.stack(t0_list, dim=0)
    tr1 = torch.stack(t1_list, dim=0)
    return [tr0, tr1], tr0[0], tr1[-1]


def test_slow_feature_metric_recovers_slow_modes_and_suppresses_fast_jitter():
    trajs, p_start, p_goal = _make_synthetic_patch_trajectories(seed=42)
    z_sum = pool_spatial_summary(trajs[0])
    assert z_sum.shape == (16, 512)

    sfa = SlowFeatureMetric.fit(trajs, k_slow=16, reg_z=1e-2)
    assert sfa.proj.shape[0] == 512 and 2 <= sfa.proj.shape[1] <= 16
    assert torch.isfinite(sfa.proj).all()
    assert float(sfa.eigenvalues[0]) <= float(sfa.eigenvalues[-1]) + 1e-6

    # Adjacent frames (differing wildly in fast flicker!) must be MUCH closer in SFA than distant slow frames!
    d_adj = float(sfa.distance(trajs[0][0], trajs[0][1]))
    d_far = float(sfa.distance(p_start, p_goal))
    assert d_far > 3.0 * d_adj, f"Expected SFA to separate slow goal from fast flicker: adj={d_adj}, far={d_far}"


def test_short_hop_graph_stitches_cross_trajectory_path_and_returns_waypoint():
    trajs, p_start, p_goal = _make_synthetic_patch_trajectories(seed=7)
    sfa = SlowFeatureMetric.fit(trajs, k_slow=16, reg_z=1e-2)
    graph = ShortHopLatentGraph(sfa, k_nn=6, knn_quantile=0.25, jump_cost=1.5)
    graph.build(trajs, stride=1)
    assert graph.num_nodes == 32

    wp, info = graph.plan_waypoint(p_start, p_goal, hop_blocks=4)
    assert wp.shape == (256, 256)
    assert info["used_graph"] is True, f"Expected cross-trajectory graph path: {info}"
    assert info["path_hops"] >= 8
    # Waypoint must be strictly closer to start than the distant cross-trajectory goal!
    d_start_wp = float(sfa.distance(p_start, wp))
    d_start_goal = float(sfa.distance(p_start, p_goal))
    assert d_start_wp < d_start_goal, f"Waypoint should be intermediate: wp={d_start_wp}, goal={d_start_goal}"


def test_short_hop_cost_prefers_settled_low_uncertainty_goal_trajectory():
    trajs, _, p_goal = _make_synthetic_patch_trajectories(seed=11)
    sfa = SlowFeatureMetric.fit(trajs, k_slow=16, reg_z=1e-2)

    # Candidate 0: settles right on goal with low velocity & low epistemic disagreement
    # Candidate 1: overshoots past goal with high terminal velocity
    # Candidate 2: high epistemic disagreement
    h = 4
    pm = torch.zeros(3, h, 256, 256)
    pm[0] = p_goal[None].expand(h, -1, -1)
    pm[1, :-1] = p_goal[None].expand(h - 1, -1, -1)
    pm[1, -1] = p_goal + 1.5
    pm[2] = p_goal[None].expand(h, -1, -1)

    pa = pm.clone()
    pb = pm.clone()
    pb[2] = pb[2] + 1.0  # epistemic uncertainty

    costs = compute_short_hop_plan_cost(pm, pa, pb, p_goal, sfa=sfa, w_sfa=0.35, lam_u=0.25, lam_brake=0.20)
    assert costs.shape == (3,)
    assert int(costs.argmin().item()) == 0
    assert float(costs[0]) < float(costs[1])
    assert float(costs[0]) < float(costs[2])
