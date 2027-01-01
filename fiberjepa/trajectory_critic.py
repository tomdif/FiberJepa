"""Action-Conditioned Counterfactual Trajectory-Ranking Critic (Pure PyTorch, zero simulator dependencies).

Scores candidate multi-block latent rollouts `(p_0, p_pred_seq, a_seq, p_goal)` to separate genuine goal-progress
trajectories (including non-myopic "get-behind-then-push" detours) from convincing failures!

Supports two training modes strictly on identical-start counterfactual rollout sets:
  - `hindsight_self_supervised`: 100% Pure-JEPA RGB+actions (ZERO simulator state/reward labels).
  - `outcome_progress`: ListNet + Bradley-Terry pairwise ranking against training-simulator progress.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

BLOCK = 4
ACT_C = 8


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    """Pure NumPy Spearman rank correlation (tie-safe)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0

    def _ranks(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        r = np.empty_like(v, dtype=np.float64)
        r[order] = np.arange(len(v), dtype=np.float64)
        return r

    rx, ry = _ranks(x), _ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / denom) if denom > 1e-12 else 0.0


class TrajectoryRankingCritic(nn.Module):
    """Action-conditioned trajectory critic scoring `(p_0, p_pred_seq, a_seq, p_goal)` -> scalar progress score."""

    def __init__(self, patch_dim: int = 256, horizon_blocks: int = 5, act_dim: int = 8, hidden: int = 192):
        super().__init__()
        self.patch_dim = patch_dim
        self.horizon_blocks = horizon_blocks
        # Explicit spatial difference maps `(p_end - p_0, p_goal - p_0, p_end - p_goal, p_end)` at 16x16!
        self.spatial_enc = nn.Sequential(
            nn.Conv2d(patch_dim * 4, hidden, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, bias=False),  # 2x2
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
            nn.Flatten(),  # 4 * hidden
        )
        act_in = horizon_blocks * BLOCK * act_dim + horizon_blocks * 3
        self.act_enc = nn.Sequential(
            nn.LayerNorm(act_in),
            nn.Linear(act_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 5),
            nn.Linear(hidden * 5, 256),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(256, 1),
        )

    def forward(
        self,
        p0: Tensor,
        p_seq: Tensor,
        a_seq: Tensor,
        p_goal: Tensor,
        ep_u_seq: Tensor | None = None,
    ) -> Tensor:
        b, h, _, d = p_seq.shape
        p_end = p_seq[:, -1]
        sp_in = torch.cat((p_end - p0, p_goal - p0, p_end - p_goal, p_end), dim=-1)
        sp_grid = sp_in.transpose(1, 2).reshape(b, d * 4, 16, 16)
        h_sp = self.spatial_enc(sp_grid)

        d_goal = (p_seq.float() - p_goal.float()[:, None]).square().mean(dim=(-1, -2))
        d_move = (p_seq.float() - p0.float()[:, None]).square().mean(dim=(-1, -2))
        eu = torch.zeros_like(d_goal) if ep_u_seq is None else ep_u_seq.float()
        if h != self.horizon_blocks:
            pad_h = self.horizon_blocks - h
            if pad_h > 0:
                a_use = torch.cat((a_seq, a_seq[:, -1:].expand(b, pad_h, BLOCK, ACT_C)), dim=1)
                d_goal = torch.cat((d_goal, d_goal[:, -1:].expand(b, pad_h)), dim=1)
                d_move = torch.cat((d_move, d_move[:, -1:].expand(b, pad_h)), dim=1)
                eu = torch.cat((eu, eu[:, -1:].expand(b, pad_h)), dim=1)
            else:
                a_use = a_seq[:, : self.horizon_blocks]
                d_goal = d_goal[:, : self.horizon_blocks]
                d_move = d_move[:, : self.horizon_blocks]
                eu = eu[:, : self.horizon_blocks]
        else:
            a_use = a_seq
        a_feat = torch.cat((a_use.float().reshape(b, -1), d_goal, d_move, eu), dim=-1).to(h_sp.dtype)
        h_ac = self.act_enc(a_feat)
        return self.head(torch.cat((h_sp, h_ac), dim=-1)).squeeze(-1)


def train_trajectory_ranking_critic(
    dataset: list[dict],
    device: torch.device,
    *,
    mode: str = "hindsight_self_supervised",
    steps: int = 500,
    lr: float = 1.5e-3,
    seed: int = 0,
) -> tuple[TrajectoryRankingCritic, dict]:
    """Train `TrajectoryRankingCritic` strictly on identical-start counterfactual rollout sets."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    H = dataset[0]["p_pred_seq"].shape[1]
    critic = TrajectoryRankingCritic(patch_dim=256, horizon_blocks=H, act_dim=ACT_C, hidden=192).to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-2)

    t0 = time.perf_counter()
    last_loss = 0.0
    for st in range(1, steps + 1):
        sc = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for pg_o in opt.param_groups:
            pg_o["lr"] = lr * sc

        item = dataset[int(rng.integers(0, len(dataset)))]
        K = item["p_pred_seq"].shape[0]
        p0 = item["p0"][None].expand(K, -1, -1).to(device=device, dtype=torch.float32)
        p_seq = item["p_pred_seq"].to(device=device, dtype=torch.float32)
        ep_u = item["ep_u_seq"].to(device=device, dtype=torch.float32)
        a_seq = item["a_seq"].to(device=device, dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if mode == "hindsight_self_supervised":
                p_end_all = item["p_true_end"].to(device=device, dtype=torch.float32)
                vis_chg = (p_end_all - p0).square().mean(dim=(-1, -2)).cpu().numpy()
                w_pick = vis_chg / max(vis_chg.sum(), 1e-8)
                losses = []
                for _ in range(2):
                    k_star = int(rng.choice(K, p=w_pick))
                    g_h = p_end_all[k_star : k_star + 1].expand(K, -1, -1)
                    scores = critic(p0, p_seq, a_seq, g_h, ep_u).float()
                    d_to_g = (p_end_all - p_end_all[k_star : k_star + 1]).square().mean(dim=(-1, -2))
                    soft_tgt = torch.softmax(-10.0 * d_to_g, dim=0)
                    l_ce = F.cross_entropy(scores[None], torch.tensor([k_star], device=device))
                    l_kl = -(soft_tgt * F.log_softmax(scores, dim=0)).sum()
                    losses.append(0.55 * l_ce + 0.45 * l_kl)
                loss = 0.5 * (losses[0] + losses[1])
            else:
                pg = item["pg"][None].expand(K, -1, -1).to(device=device, dtype=torch.float32)
                progs = torch.from_numpy(item["progs"]).to(device=device, dtype=torch.float32)
                scores = critic(p0, p_seq, a_seq, pg, ep_u).float()
                p_std = progs.std().clamp_min(10.0)
                p_norm = (progs - progs.mean()) / p_std
                tgt_dist = torch.softmax(3.0 * p_norm, dim=0)
                l_list = -(tgt_dist * F.log_softmax(scores, dim=0)).sum()
                diff_y = progs[:, None] - progs[None, :]
                diff_s = scores[:, None] - scores[None, :]
                valid_pair = diff_y > 10.0
                l_pair = F.softplus(-diff_s[valid_pair]).mean() if valid_pair.any() else l_list.new_zeros(())
                loss = l_list + 0.75 * l_pair

        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.item())

    critic.eval()
    rhos, top1_p = [], []
    with torch.no_grad():
        for item in dataset:
            K = item["p_pred_seq"].shape[0]
            p0 = item["p0"][None].expand(K, -1, -1).to(device=device, dtype=torch.float32)
            p_seq = item["p_pred_seq"].to(device=device, dtype=torch.float32)
            ep_u = item["ep_u_seq"].to(device=device, dtype=torch.float32)
            a_seq = item["a_seq"].to(device=device, dtype=torch.float32)
            pg = item["pg"][None].expand(K, -1, -1).to(device=device, dtype=torch.float32)
            sc_v = critic(p0, p_seq, a_seq, pg, ep_u).float().cpu().numpy()
            rhos.append(spearman_rho(sc_v, item["progs"]))
            top1_p.append(float(item["progs"][int(np.argmax(sc_v))]))
    return critic, {
        "mode": mode,
        "steps": steps,
        "params": sum(p.numel() for p in critic.parameters()),
        "final_loss": round(last_loss, 4),
        "train_spearman_vs_progress": round(float(np.mean(rhos)), 4),
        "train_top1_mean_progress": round(float(np.mean(top1_p)), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
