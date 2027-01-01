"""Unit tests for 64-candidate counterfactual diagnostic & TrajectoryRankingCritic."""

from __future__ import annotations

import numpy as np
import torch

from fiberjepa.trajectory_critic import (
    TrajectoryRankingCritic,
    train_trajectory_ranking_critic,
)
from fiberjepa.trajectory_critic import spearman_rho as _spearman_rho


def test_spearman_rho_exact():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(_spearman_rho(x, x * 2.0 + 3.0) - 1.0) < 1e-9
    assert abs(_spearman_rho(x, -x) + 1.0) < 1e-9


def test_trajectory_ranking_critic_hindsight_and_outcome_training():
    torch.manual_seed(0)
    K, H = 8, 5
    fake_ds = [
        {
            "seed": 1,
            "init_dist": 100.0,
            "p0": torch.randn(256, 256, dtype=torch.float16),
            "pg": torch.randn(256, 256, dtype=torch.float16),
            "p_pred_seq": torch.randn(K, H, 256, 256, dtype=torch.float16),
            "ep_u_seq": torch.rand(K, H, dtype=torch.float16),
            "a_seq": torch.randn(K, H, 4, 8, dtype=torch.float16),
            "p_true_end": torch.randn(K, 256, 256, dtype=torch.float16),
            "progs": np.linspace(-20.0, 60.0, K, dtype=np.float32),
            "hits": np.zeros(K, dtype=np.bool_),
        }
    ]
    c_h, info_h = train_trajectory_ranking_critic(
        fake_ds, torch.device("cpu"), mode="hindsight_self_supervised", steps=3, seed=0
    )
    assert isinstance(c_h, TrajectoryRankingCritic)
    assert np.isfinite(info_h["final_loss"])

    c_o, info_o = train_trajectory_ranking_critic(
        fake_ds, torch.device("cpu"), mode="outcome_progress", steps=3, seed=0
    )
    assert isinstance(c_o, TrajectoryRankingCritic)
    assert np.isfinite(info_o["final_loss"])
