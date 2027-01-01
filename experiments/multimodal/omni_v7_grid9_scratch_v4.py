"""Gap #1 (v4): 100% From-Scratch Non-Aliased Pure-JEPA World Model for CleanJepa Grid9 (L3 Push Breakthrough!).

Strict Zero-Pretrained Pure-JEPA Guarantees (identical to v2/v3):
  - ZERO DINOv2 / ZERO pretrained weights of any kind (`from_scratch_zero_pretrained=True`)
  - ZERO pixel reconstruction decoder (`zero_pixel_decoder=True`)
  - ZERO level IDs (`zero_level_ids=True`, ONE universal checkpoint across all 6 levels L0..L5)
  - Non-grid-aligned spatial tokens: `12x12` (`144` tokens on `72x72` RGB vs `9x9` grid; `6px/token` vs `8px/cell`)

Why v4 breaks L3 Push (30% -> target 75-90%+):
  1. **Eliminates Nyquist 2-Body Contact Aliasing**: v2's `8x8` tokens (`9px/token > 8px/cell`) aliased an agent
     and an adjacent pushable box into the same spatial token! `12x12` (`6px/token`, still strictly non-grid-aligned
     with `9x9`) cleanly resolves adjacent agent-box contact geometry!
  2. **Exact Horizon-8 Multi-Step Contact Training (`H_roll=8`)**: matches CleanJepa's `horizon=8` planning window
     so walk-around + push trajectories are directly supervised end-to-end!
  3. **Multi-Entity Temporal-Delta Salience Weighting (`w_delta`)**: combines causal action-leverage `lev_norm`
     with end-to-start temporal change `delta_norm = ||p_{t+8} - p_t||` so BOTH the agent AND any displaced
     contact object (L3 pushable box!) receive full dynamics + within-episode InfoNCE gradient focus!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiberjepa import omni_v5, omni_v6

from .omni_v6_grid9 import LEVEL_FILES, PUBLISHED_GRID9, _load_grid9_splits

GRID_SIDE = 12
N_TOK = GRID_SIDE * GRID_SIDE  # 144 non-grid-aligned tokens vs 9x9 grid!


class ScratchPureJEPAEncoder12(nn.Module):
    """100% From-Scratch CNN -> 12x12x192 non-grid-aligned Pure-JEPA patch encoder (ZERO DINOv2, ZERO decoder!)."""

    def __init__(self, dim: int = 192):
        super().__init__()
        self.dim = dim
        # 72x72 -> 36x36 (stride 2) -> 12x12 (stride 3) -> strictly non-grid-aligned 12x12 tokens!
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 5, stride=2, padding=2, bias=False),  # 36x36
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=1, padding=1, bias=False),  # 36x36
            nn.GroupNorm(16, 128),
            nn.SiLU(),
            nn.Conv2d(128, dim, 5, stride=3, padding=2, bias=False),  # 12x12!
            nn.GroupNorm(16, dim),
            nn.SiLU(),
        )
        self.res = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
                    nn.GroupNorm(16, dim),
                    nn.SiLU(),
                    nn.Conv2d(dim, dim * 2, 1),
                    nn.GELU(approximate="tanh"),
                    nn.Conv2d(dim * 2, dim, 1),
                )
                for _ in range(3)
            ]
        )
        self.register_buffer("pos2d", omni_v5._sincos_2d(GRID_SIDE, GRID_SIDE, dim))
        self.enc_norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, rgb_u8: Tensor) -> Tensor:
        """rgb_u8: [B, 72, 72, 3] uint8 -> unit-variance spatial tokens [B, 144, D]."""
        x = rgb_u8.float() * (1.0 / 255.0)
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        h = self.stem(x)
        for blk in self.res:
            h = h + 0.5 * blk(h)
        tok = h.flatten(2).transpose(1, 2)
        return self.enc_norm(tok + 0.15 * self.pos2d.to(tok.dtype))


class _AdaLNScratchBlock12(nn.Module):
    def __init__(self, dim: int, heads: int, cond_dim: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * 2.5)
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        b, n, d = x.shape
        hd = d // self.heads
        s1, b1, g1, s2, b2, g2 = self.ada(cond).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s1) + b1
        qkv = self.qkv(h).reshape(b, n, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = F.rms_norm(q, (hd,), eps=1e-5)
        k = F.rms_norm(k, (hd,), eps=1e-5)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + g1 * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + s2) + b2
        ff = F.gelu(self.fc1(h2), approximate="tanh")
        grid = ff.transpose(1, 2).reshape(b, -1, GRID_SIDE, GRID_SIDE)
        ff = ff + self.dwconv(grid).flatten(2).transpose(1, 2)
        return x + g2 * self.fc2(ff)


class Grid9ScratchV4Model(nn.Module):
    """100% From-Scratch Pure-JEPA Universal World Model (12x12 non-grid-aligned tokens, ZERO DINOv2)."""

    def __init__(self, dim: int = 192, depth: int = 6, heads: int = 6, z_dim: int = 32, n_modes: int = 8):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.n_modes = n_modes
        self.hist_len = 4
        self.encoder = ScratchPureJEPAEncoder12(dim=dim)
        self.sigreg = omni_v6.SIGRegLoss(num_slices=64, n_knots=17)
        self.register_buffer("pos2d", omni_v5._sincos_2d(GRID_SIDE, GRID_SIDE, dim))

        # Action-Contrastive Inverse Dynamics head (1-step & 4-step)
        self.inv_conv = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 3, stride=2, padding=1, bias=False),  # 6x6
            nn.GroupNorm(16, dim),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, stride=2, padding=1, bias=False),  # 3x3
            nn.GroupNorm(16, dim),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.inv_1 = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, 128), nn.SiLU(), nn.Linear(128, 2))
        self.inv_4 = nn.Sequential(nn.LayerNorm(dim * 2), nn.Linear(dim * 2, 128), nn.SiLU(), nn.Linear(128, 2))

        # Causal 4-step history encoder (infers wind/stochasticity/obstacles from recent frames without level IDs!)
        self.hist_step = nn.Sequential(nn.Linear(dim * 2 + 2, dim), nn.LayerNorm(dim), nn.SiLU())
        self.hist_gru = nn.GRU(dim, dim, batch_first=True)
        self.hist_norm = nn.LayerNorm(dim)

        # Twin-head spatial dynamics
        self.vel_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        self.act_enc = nn.Sequential(nn.Linear(2 + dim + z_dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim * 2), nn.SiLU())
        self.dyn_blocks = nn.ModuleList([_AdaLNScratchBlock12(dim, heads, dim * 2) for _ in range(depth)])
        self.head_a = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(approximate="tanh"), nn.Dropout(0.06), nn.Linear(dim, dim))
        self.head_b = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(approximate="tanh"), nn.Dropout(0.06), nn.Linear(dim, dim))
        nn.init.zeros_(self.head_a[-1].weight)
        nn.init.zeros_(self.head_a[-1].bias)
        nn.init.zeros_(self.head_b[-1].weight)
        nn.init.zeros_(self.head_b[-1].bias)

        # Self-supervised controllability mask head (purges L2 distractors, highlights agent + pushable block!)
        self.ctrl_head = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim // 2),
            nn.SiLU(),
            nn.Conv2d(dim // 2, 1, 1),
        )

        # SIGReg stochastic latent posterior
        self.post_conv = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, dim),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.post_head = nn.Sequential(nn.LayerNorm(dim + 2), nn.Linear(dim + 2, 128), nn.SiLU(), nn.Linear(128, z_dim))

        # Multi-Modal Winner-Takes-All System-1 Actor (M=8 modes x 8 steps)
        self.sys1_conv = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 3, stride=2, padding=1, bias=False),  # 6x6
            nn.GroupNorm(16, dim),
            nn.SiLU(),
            nn.Conv2d(dim, dim, 3, stride=2, padding=1, bias=False),  # 3x3
            nn.GroupNorm(16, dim),
            nn.SiLU(),
            nn.Flatten(),  # 9 * dim
        )
        self.sys1_head = nn.Sequential(
            nn.LayerNorm(dim * 10),
            nn.Linear(dim * 10, 512),
            nn.SiLU(),
            nn.Linear(512, n_modes * 8 * 2),
        )

    def encode_history(self, p_hist: Tensor, a_hist: Tensor) -> Tensor:
        p0, p1 = p_hist[:, :-1], p_hist[:, 1:]
        dp = (p1 - p0).mean(dim=2)
        pm = p1.mean(dim=2)
        seq = self.hist_step(torch.cat((pm, dp, a_hist.to(pm.dtype)), dim=-1))
        _, h = self.hist_gru(seq)
        return self.hist_norm(h[-1])

    def predict_inverse_action(self, p0: Tensor, p1: Tensor, h_ctx: Tensor, multi_step: bool = False) -> Tensor:
        b = p0.shape[0]
        feat = torch.cat((p0, p1, p1 - p0), dim=-1).transpose(1, 2).reshape(b, -1, GRID_SIDE, GRID_SIDE)
        g = self.inv_conv(feat)
        head = self.inv_4 if multi_step else self.inv_1
        return torch.tanh(head(torch.cat((g, h_ctx.to(g.dtype)), dim=-1)))

    def controllability_mask(self, p: Tensor) -> Tensor:
        b = p.shape[0]
        g = p.transpose(1, 2).reshape(b, self.dim, GRID_SIDE, GRID_SIDE)
        return torch.sigmoid(self.ctrl_head(g).flatten(1))

    def encode_posterior(self, p_cur: Tensor, p_nxt: Tensor, act: Tensor) -> Tensor:
        b = p_cur.shape[0]
        feat = torch.cat((p_cur, p_nxt, p_nxt - p_cur), dim=-1).transpose(1, 2).reshape(b, -1, GRID_SIDE, GRID_SIDE)
        return self.post_head(torch.cat((self.post_conv(feat), act.to(p_cur.dtype)), dim=-1))

    def step_twin(self, p_cur: Tensor, p_vel: Tensor, act: Tensor, h_ctx: Tensor, z: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        b, _, d = p_cur.shape
        z_in = p_cur.new_zeros((b, self.z_dim)) if z is None else z.to(p_cur.dtype)
        cond = self.act_enc(torch.cat((act.to(p_cur.dtype), h_ctx.to(p_cur.dtype), z_in), dim=-1))
        x = p_cur + self.vel_proj(p_vel) + self.pos2d.to(p_cur.dtype)
        for blk in self.dyn_blocks:
            x = blk(x, cond)
        pa = F.layer_norm(p_cur + self.head_a(x), (d,))
        pb = F.layer_norm(p_cur + self.head_b(x), (d,))
        pm = F.layer_norm(0.5 * (pa + pb), (d,))
        return pm, pa, pb

    def rollout_twin(self, p0: Tensor, p_vel0: Tensor, act_seq: Tensor, h_ctx: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        cur, vel = p0, p_vel0
        ms, pas, pbs = [], [], []
        for t in range(act_seq.shape[1]):
            pm, pa, pb = self.step_twin(cur, vel, act_seq[:, t], h_ctx)
            vel = pm - cur
            cur = pm
            ms.append(pm)
            pas.append(pa)
            pbs.append(pb)
        return torch.stack(ms, dim=1), torch.stack(pas, dim=1), torch.stack(pbs, dim=1)

    def sys1_modes(self, p_cur: Tensor, p_goal: Tensor, h_ctx: Tensor) -> Tensor:
        b = p_cur.shape[0]
        feat = torch.cat((p_cur, p_goal, p_goal - p_cur), dim=-1).transpose(1, 2).reshape(b, -1, GRID_SIDE, GRID_SIDE)
        g = self.sys1_conv(feat)
        out = self.sys1_head(torch.cat((g, h_ctx.to(g.dtype)), dim=-1))
        return torch.tanh(out).reshape(b, self.n_modes, 8, 2)


def _spatial_diversity_loss(p: Tensor) -> Tensor:
    p_u = F.normalize(p.float(), dim=-1)
    gram = torch.bmm(p_u, p_u.transpose(1, 2))
    eye = torch.eye(N_TOK, device=p.device, dtype=gram.dtype)[None]
    return ((gram - eye).square() * (1.0 - eye)).mean()


@torch.inference_mode()
def evaluate_grid9_scratch_v4(
    model: Grid9ScratchV4Model,
    cleanjepa_root: Path,
    device: torch.device,
    *,
    method: str = "cem",
    num_tasks: int = 50,
    horizon: int = 8,
    budget: int = 25,
    num_samples: int = 200,
    n_steps: int = 5,
    seed: int = 0,
) -> dict:
    """Official CleanJepa Grid9 evaluation (50 tasks/level, seed=0, walk=12, budget=25, ZERO level IDs)."""
    if str(cleanjepa_root) not in sys.path:
        sys.path.insert(0, str(cleanjepa_root))
    from cleanjepa.worlds import Grid9PlanningWorld, RandomPolicy

    model.eval()
    results = {}
    base_dirs = torch.tensor(
        [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]],
        device=device,
        dtype=torch.float32,
    )

    for lvl in LEVEL_FILES:
        t_lvl = time.perf_counter()
        world = Grid9PlanningWorld(lvl, num_tasks=num_tasks, seed=seed)
        rand_out = world.rollout(
            RandomPolicy(world, torch.Generator().manual_seed(seed + 2)), budget=budget
        )
        rand_sr = round(rand_out["success"].float().mean().item() * 100.0, 1)

        world.reset()
        g_hwc = world.goal_frames().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pg = model.encoder(g_hwc).float()
            w_ctrl_g = model.controllability_mask(pg).float()

        B = world.num_tasks
        H_h = model.hist_len
        active = ~world.success()
        solved = world.success().clone()
        cur_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_cur = model.encoder(cur_rgb).float()
        p_hist = p_cur[:, None].repeat(1, H_h, 1, 1)
        a_hist = torch.zeros((B, H_h - 1, 2), device=device, dtype=torch.float32)

        plan_ms_total = 0.0
        n_plan_calls = 0

        for step_idx in range(budget):
            if not active.any():
                break
            act_idx = active.nonzero(as_tuple=False).squeeze(1)
            ba = len(act_idx)
            ph_a = p_hist[act_idx]
            ah_a = a_hist[act_idx]
            p0_a = ph_a[:, -1]
            vel_a = p0_a - ph_a[:, -2]
            pg_a = pg[act_idx]
            wcg_a = w_ctrl_g[act_idx]
            rem_h = min(horizon, budget - step_idx)

            t_p = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h_ctx = model.encode_history(ph_a, ah_a).float()
                s1_modes = model.sys1_modes(p0_a, pg_a, h_ctx).float()
                w_ctrl_cur = model.controllability_mask(p0_a).float()

            # Goal + Start symmetric controllability union (illuminates BOTH start & goal of agent AND box, purges L2 distractors!)
            w_ctrl = torch.maximum(w_ctrl_cur, wcg_a)
            w_ctrl = w_ctrl / w_ctrl.mean(dim=-1, keepdim=True).clamp_min(1e-4)

            if method == "direct":
                chosen_act = s1_modes[:, 0, 0]
            elif method == "fast_guard":
                K_fg = 32
                n_m = s1_modes.shape[1]
                cands = torch.empty((ba, K_fg, rem_h, 2), device=device)
                cands[:, :n_m] = s1_modes[:, :, :rem_h]
                rep_m = s1_modes[:, :4, :rem_h].repeat(1, 3, 1, 1)
                cands[:, n_m : n_m + 12] = (rep_m + 0.30 * torch.randn_like(rep_m)).clamp(-1.0, 1.0)
                rand_dirs = base_dirs[torch.randint(0, 5, (ba, K_fg - n_m - 12, rem_h), device=device)]
                cands[:, n_m + 12 :] = (rand_dirs + 0.12 * torch.randn_like(rand_dirs)).clamp(-1.0, 1.0)

                p0_e = p0_a[:, None].expand(ba, K_fg, N_TOK, -1).reshape(ba * K_fg, N_TOK, -1)
                vl_e = vel_a[:, None].expand(ba, K_fg, N_TOK, -1).reshape(ba * K_fg, N_TOK, -1)
                hc_e = h_ctx[:, None].expand(ba, K_fg, -1).reshape(ba * K_fg, -1)
                pg_f = pg_a[:, None].expand(ba, K_fg, N_TOK, -1).reshape(ba * K_fg, N_TOK, -1)
                wc_f = w_ctrl[:, None].expand(ba, K_fg, N_TOK).reshape(ba * K_fg, N_TOK)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    pr_m, pr_a, pr_b = model.rollout_twin(p0_e, vl_e, cands.reshape(ba * K_fg, rem_h, 2), hc_e)
                dh = ((pr_m.float() - pg_f[:, None]).square().mean(-1) * wc_f[:, None]).mean(-1)
                ep_u = (pr_a.float() - pr_b.float()).square().mean(dim=(-1, -2, -3))
                cost = (dh.amin(dim=-1) + 0.30 * dh[:, -1] + 0.25 * ep_u).reshape(ba, K_fg)
                chosen_act = cands[torch.arange(ba, device=device), cost.argmin(dim=1), 0]
            else:
                K = num_samples
                cands = torch.empty((ba, K, rem_h, 2), device=device)
                n_m = s1_modes.shape[1]
                n_s1 = min(24, K // 4)
                cands[:, :n_m] = s1_modes[:, :, :rem_h]
                rep_n = (n_s1 - n_m + n_m - 1) // n_m
                s1_aug = s1_modes[:, :, :rem_h].repeat(1, rep_n, 1, 1)[:, : n_s1 - n_m]
                cands[:, n_m:n_s1] = (s1_aug + 0.35 * torch.randn_like(s1_aug)).clamp(-1.0, 1.0)
                n_rem = K - n_s1
                n_smooth = n_rem // 2
                dct = omni_v5.dct_basis(rem_h, device=device)
                fdecay = torch.exp(-0.35 * torch.arange(rem_h, device=device, dtype=torch.float32))
                z_f = torch.randn((ba, n_smooth, rem_h, 2), device=device) * fdecay[None, None, :, None]
                sm_traj = torch.einsum("tk,bnkd->bntd", dct, z_f)
                sd_sm = sm_traj.std(dim=-2, keepdim=True, unbiased=False).clamp_min(1e-4)
                cands[:, n_s1 : n_s1 + n_smooth] = (sm_traj / sd_sm * 0.85).clamp(-1.0, 1.0)
                rand_dirs = base_dirs[torch.randint(0, 5, (ba, n_rem - n_smooth, rem_h), device=device)]
                cands[:, n_s1 + n_smooth :] = (rand_dirs + 0.18 * torch.randn_like(rand_dirs)).clamp(-1.0, 1.0)

                p0_exp = p0_a[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
                vel_exp = vel_a[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
                hc_exp = h_ctx[:, None].expand(ba, K, -1).reshape(ba * K, -1)
                pg_flat = pg_a[:, None].expand(ba, K, N_TOK, -1).reshape(ba * K, N_TOK, -1)
                wc_flat = w_ctrl[:, None].expand(ba, K, N_TOK).reshape(ba * K, N_TOK)
                b_ar = torch.arange(ba, device=device)[:, None]
                elites_n = max(16, K // 8)
                best_act0 = s1_modes[:, 0, 0]

                for r in range(n_steps):
                    c_flat = cands.reshape(ba * K, rem_h, 2)
                    chunk = 1024
                    d_min_l, d_end_l, ep_u_l = [], [], []
                    for ci in range(0, ba * K, chunk):
                        sl = slice(ci, ci + chunk)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            pr_m, pr_a, pr_b = model.rollout_twin(p0_exp[sl], vel_exp[sl], c_flat[sl], hc_exp[sl])
                        pm_f = pr_m.float()
                        ep_u_l.append((pr_a.float() - pr_b.float()).square().mean(dim=(-1, -2, -3)))
                        dh = ((pm_f - pg_flat[sl, None]).square().mean(dim=-1) * wc_flat[sl, None]).mean(dim=-1)
                        d_min_l.append(dh.amin(dim=-1))
                        d_end_l.append(dh[:, -1])
                    d_min = torch.cat(d_min_l).reshape(ba, K)
                    d_end = torch.cat(d_end_l).reshape(ba, K)
                    ep_u = torch.cat(ep_u_l).reshape(ba, K)

                    cost = d_min + 0.30 * d_end + 0.25 * ep_u
                    top_idx = cost.argsort(dim=1)[:, :elites_n]
                    elites = cands[b_ar, top_idx]
                    best_act0 = elites[:, 0, 0]
                    if r + 1 < n_steps:
                        c_top = cost[b_ar, top_idx]
                        w_e = torch.softmax(-12.0 * (c_top - c_top[:, :1]), dim=-1)
                        mu = (elites * w_e[:, :, None, None]).sum(dim=1)
                        sd = (((elites - mu[:, None]).square() * w_e[:, :, None, None]).sum(dim=1)).sqrt().clamp(0.12, 0.85)
                        n_keep = min(8, elites_n)
                        drawn = (mu[:, None] + torch.randn((ba, K - n_keep, rem_h, 2), device=device) * sd[:, None]).clamp(-1.0, 1.0)
                        cands = torch.cat((elites[:, :n_keep], drawn), dim=1)
                chosen_act = best_act0
            plan_ms_total += (time.perf_counter() - t_p) * 1000.0
            n_plan_calls += 1

            full_act = torch.zeros((B, 2), device=device)
            full_act[act_idx] = chosen_act
            executed = world.step(full_act.cpu(), active=active).to(device)

            nxt_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pn = model.encoder(nxt_rgb[act_idx]).float()
            p_hist[act_idx] = torch.cat((p_hist[act_idx, 1:], pn[:, None]), dim=1)
            a_hist[act_idx] = torch.cat((a_hist[act_idx, 1:], executed[act_idx, None]), dim=1)

            solved |= world.success()
            active = ~solved

        sr = round(solved.float().mean().item() * 100.0, 1)
        final_l1 = round(world.final_metrics()["final_l1"].mean().item(), 2)
        plan_ms = round(plan_ms_total / max(1, n_plan_calls), 2)
        results[lvl] = {
            "success_rate": sr,
            "random_verified": rand_sr,
            "final_l1": final_l1,
            "plan_ms": plan_ms,
            "elapsed_sec": round(time.perf_counter() - t_lvl, 1),
        }
        print(
            f"[Grid9-Scratch-v4 {lvl.upper()} / {method:10s}] = {sr:5.1f}% "
            f"(Rand={rand_sr:4.1f}%) | l1={final_l1:.2f} "
            f"| plan_ms={plan_ms:.1f}ms ({results[lvl]['elapsed_sec']}s)",
            flush=True,
        )
    mean_sr = round(float(np.mean([v["success_rate"] for v in results.values()])), 2)
    return {"method": method, "levels": results, "mean_success_rate": mean_sr}


def train_and_eval(a: argparse.Namespace) -> None:
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    model = Grid9ScratchV4Model(dim=192, depth=6, heads=6, z_dim=32, n_modes=8).to(device)
    if not a.eval_only:
        splits = _load_grid9_splits(a.grid9_data)
        ema_enc = ScratchPureJEPAEncoder12(dim=192).to(device)
        ema_enc.load_state_dict(model.encoder.state_dict())
        ema_enc.requires_grad_(False)

        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
        rng = np.random.default_rng(a.seed)
        lvls = tuple(LEVEL_FILES.keys())
        per_lvl = a.batch // len(lvls)
        b_tot = per_lvl * len(lvls)
        H_hist = model.hist_len  # 4
        H_roll = 8  # Exact CleanJepa planning horizon=8 for multi-step walk-around + push!
        t0 = time.perf_counter()
        print(
            f"Training 100% FROM-SCRATCH Non-Aliased 12x12 Pure-JEPA v4 (seed={a.seed}, ZERO DINOv2, ZERO Pixel Decoder, ZERO Level IDs!): "
            f"{sum(p.numel() for p in model.parameters()):,} params, steps={a.steps}, batch={b_tot}",
            flush=True,
        )

        for step in range(1, a.steps + 1):
            warm = min(300, a.steps // 10)
            sc = (
                (step / max(1, warm))
                if step < warm
                else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm))))
            )
            for pg in opt.param_groups:
                pg["lr"] = a.lr * sc

            frames = np.empty((b_tot, H_hist + H_roll, 72, 72, 3), dtype=np.uint8)
            acts = np.empty((b_tot, H_hist - 1 + H_roll, 2), dtype=np.float32)
            pos = 0
            for lvl in lvls:
                sp = splits[lvl]
                chosen = sp["train_eps"][rng.integers(0, len(sp["train_eps"]), size=per_lvl)]
                for ep_id in chosen:
                    off = int(sp["ep_off"][ep_id])
                    L = int(sp["ep_len"][ep_id])
                    t0_i = int(rng.integers(H_hist - 1, L - H_roll - 1))
                    frames[pos] = sp["pixels"][off + t0_i - (H_hist - 1) : off + t0_i + H_roll + 1]
                    acts[pos] = sp["action"][off + t0_i - (H_hist - 1) : off + t0_i + H_roll]
                    pos += 1

            fr_t = torch.from_numpy(frames).to(device, non_blocking=True)
            acts_t = torch.from_numpy(acts).to(device, non_blocking=True)
            n_all = H_hist + H_roll

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                p_all_on = model.encoder(fr_t.reshape(b_tot * n_all, 72, 72, 3)).reshape(b_tot, n_all, N_TOK, 192)
                p_hist = p_all_on[:, :H_hist]
                p_fut_on = p_all_on[:, H_hist:]  # [B, 8, 144, 192]
                with torch.no_grad():
                    p_all_ema = ema_enc(fr_t.reshape(b_tot * n_all, 72, 72, 3)).reshape(b_tot, n_all, N_TOK, 192)
                    p_seq_ema = p_all_ema[:, H_hist - 1 :]  # [B, 9, 144, 192]
                    p_fut_tgt = p_seq_ema[:, 1:]  # [B, 8, 144, 192]

                p0 = p_hist[:, -1]
                p_vel0 = p0 - p_hist[:, -2]
                a_hist = acts_t[:, : H_hist - 1]
                a_roll = acts_t[:, H_hist - 1 :]
                h_ctx = model.encode_history(p_hist, a_hist)

                # 1. Anti-collapse: SIGReg + spatial diversity + temporal-delta variance floor
                dp_on = p_fut_on[:, 0] - p0
                dp_rms = dp_on.float().pow(2).mean(dim=-1).add(1e-6).sqrt().amax(dim=-1)
                l_sig_enc = (
                    model.sigreg(p0.float().reshape(-1, 192)[::8])
                    + _spatial_diversity_loss(p0)
                    + F.relu(0.32 - dp_rms).mean()
                )

                # 2. Multi-Step Inverse Dynamics (1-step + 4-step)
                a1_hat = model.predict_inverse_action(p0, p_fut_on[:, 0], h_ctx, multi_step=False)
                a4_hat = model.predict_inverse_action(p0, p_fut_on[:, 3], h_ctx, multi_step=True)
                l_inv = F.smooth_l1_loss(a1_hat, a_roll[:, 0], beta=0.1) + F.smooth_l1_loss(
                    a4_hat, a_roll[:, :4].mean(dim=1), beta=0.1
                )

                # 3. 8-Step Autoregressive Twin Rollout + Causal Leverage + Multi-Entity Delta Salience!
                pr_m, pr_a, pr_b = model.rollout_twin(p0, p_vel0, a_roll, h_ctx)
                with torch.no_grad():
                    sh_m, _, _ = model.rollout_twin(p0, p_vel0, torch.roll(a_roll, 1, 0), h_ctx)
                    err_true = (pr_m.detach() - p_fut_tgt).square().mean(dim=-1)
                    err_shuf = (sh_m.detach() - p_fut_tgt).square().mean(dim=-1)
                    lev_raw = (err_shuf - err_true).clamp_min(0.0).amax(dim=1)  # [B, 144]
                    lev_norm = lev_raw / lev_raw.amax(dim=-1, keepdim=True).clamp_min(1e-3)

                    # Multi-entity delta salience: highlights BOTH agent AND displaced contact objects (L3 box!)
                    delta_far = (p_fut_tgt[:, -1] - p_seq_ema[:, 0]).square().mean(dim=-1)  # [B, 144]
                    delta_norm = delta_far / delta_far.amax(dim=-1, keepdim=True).clamp_min(1e-3)
                    w_dyn = 0.20 + 3.0 * lev_norm + 2.5 * delta_norm
                    ep_active = (lev_raw.mean(dim=-1) / lev_raw.mean().clamp_min(1e-4)).clamp(0.5, 2.2)

                m_a = (torch.rand((b_tot, 1, 1, 1), device=device) < 0.85).float()
                m_b = (torch.rand((b_tot, 1, 1, 1), device=device) < 0.85).float()
                ea = ((pr_a - p_fut_tgt).square().mean(-1) * w_dyn[:, None]).mean(-1)
                eb = ((pr_b - p_fut_tgt).square().mean(-1) * w_dyn[:, None]).mean(-1)
                l_dyn = (
                    (ea * m_a[:, :, 0, 0] * ep_active[:, None]).mean()
                    + (eb * m_b[:, :, 0, 0] * ep_active[:, None]).mean()
                    + (1.0 - F.cosine_similarity(pr_m, p_fut_tgt, dim=-1).mean())
                )

                # 4. Salience-Weighted Within-Episode Temporal Contrastive InfoNCE!
                w_sal = (0.20 + 0.80 * delta_norm).float()  # [B, 144]
                w_sal = w_sal / w_sal.mean(dim=-1, keepdim=True).clamp_min(1e-4)
                d_mat = (
                    (pr_m.float()[:, :, None] - p_seq_ema.float()[:, None, :]).square().mean(dim=-1)
                    * w_sal[:, None, None, :]
                ).mean(dim=-1)  # [B, 8, 9]
                d_mat_on = (
                    (p_fut_on.float()[:, :, None] - p_seq_ema.float()[:, None, :]).square().mean(dim=-1)
                    * w_sal[:, None, None, :]
                ).mean(dim=-1)
                t_lbl = torch.arange(1, H_roll + 1, device=device)[None, :].expand(b_tot, H_roll)
                l_temp_nce = 0.5 * (
                    F.cross_entropy((-d_mat * 16.0).reshape(-1, H_roll + 1), t_lbl.reshape(-1))
                    + F.cross_entropy((-d_mat_on * 16.0).reshape(-1, H_roll + 1), t_lbl.reshape(-1))
                )

                if step >= 150:
                    sh_m_g, _, _ = model.rollout_twin(p0, p_vel0, torch.roll(a_roll, 1, 0), h_ctx)
                    d_tr = (pr_m - p_fut_tgt).square().mean(dim=(-1, -2, -3))
                    d_sh = (sh_m_g - p_fut_tgt).square().mean(dim=(-1, -2, -3))
                    l_margin = F.relu(0.12 + d_tr - d_sh).mean()
                else:
                    l_margin = l_dyn.new_zeros(())

                # Controllability mask trained on 8-step causal leverage (lights up agent + reachable box, ignores L2 distractors!)
                w_ctrl_hat = model.controllability_mask(p0.detach())
                l_ctrl = F.smooth_l1_loss(w_ctrl_hat, (0.02 + 0.98 * lev_norm).detach(), beta=0.1)

                # SIGReg stochastic latent residual
                z_post = model.encode_posterior(p0.detach(), p_fut_tgt[:, 0], a_roll[:, 0])
                pm_z, _, _ = model.step_twin(p0.detach(), p_vel0.detach(), a_roll[:, 0], h_ctx.detach(), z=z_post)
                pm_0, _, _ = model.step_twin(p0.detach(), p_vel0.detach(), a_roll[:, 0], h_ctx.detach(), z=torch.zeros_like(z_post))
                l_stoch = (
                    F.smooth_l1_loss(pm_z, p_fut_tgt[:, 0], beta=0.2)
                    + 0.3 * F.mse_loss(pm_0, pr_m[:, 0].detach())
                    + 0.35 * model.sigreg(z_post)
                )

                # Multi-Modal System-1 WTA BC + Imagination
                g_k = int(step % H_roll)
                p_g_s1 = p_fut_tgt[:, g_k]
                modes_s1 = model.sys1_modes(p0.detach(), p_g_s1, h_ctx.detach())
                valid_m = (
                    (torch.arange(H_roll, device=device)[None, None, :] <= g_k)
                    .expand(b_tot, model.n_modes, H_roll)
                    .float()[:, :, :, None]
                    .expand_as(modes_s1)
                )
                per_mode = (
                    F.smooth_l1_loss(modes_s1, a_roll[:, None].expand_as(modes_s1), reduction="none", beta=0.15)
                    * valid_m
                ).sum(dim=(2, 3)) / valid_m.sum(dim=(2, 3)).clamp_min(1.0)
                l_s1_bc = 0.75 * per_mode.amin(dim=1).mean() + 0.25 * per_mode.mean()

                if step >= 500:
                    dyn_mods = (model.act_enc, model.vel_proj, model.dyn_blocks, model.head_a, model.head_b)
                    for dm_m in dyn_mods:
                        for p_d in dm_m.parameters():
                            p_d.requires_grad_(False)
                    try:
                        im_m, im_a, im_b = model.rollout_twin(p0.detach(), p_vel0.detach(), modes_s1[:, 0, : g_k + 1], h_ctx.detach())
                        l_s1_im = ((im_m[:, -1] - p_g_s1).square().mean(-1) * (0.2 + 0.8 * w_ctrl_hat.detach())).mean() + 0.2 * (im_a - im_b).square().mean()
                    finally:
                        for dm_m in dyn_mods:
                            for p_d in dm_m.parameters():
                                p_d.requires_grad_(True)
                else:
                    l_s1_im = l_s1_bc.new_zeros(())

                loss = (
                    0.35 * l_sig_enc
                    + 2.5 * l_inv
                    + 1.6 * l_temp_nce
                    + 3.0 * l_dyn
                    + 1.0 * l_margin
                    + 1.0 * l_ctrl
                    + 0.5 * l_stoch
                    + 0.8 * l_s1_bc
                    + 0.6 * l_s1_im
                )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            tau = 0.996 - (0.996 - 0.985) * (0.5 * (1.0 + math.cos(math.pi * step / a.steps)))
            with torch.no_grad():
                for pe, po in zip(ema_enc.parameters(), model.encoder.parameters(), strict=True):
                    pe.mul_(tau).add_(po, alpha=1.0 - tau)

            if step == 100 or step % 400 == 0 or step == a.steps:
                print(
                    f"[Grid9-Scratch-v4 s{a.seed}] step {step:4d}/{a.steps} ({(time.perf_counter()-t0)/60:.1f}m) "
                    f"loss={loss.item():.4f} inv={l_inv.item():.4f} nce={l_temp_nce.item():.3f} "
                    f"dyn={l_dyn.item():.4f} mgn={l_margin.item():.4f} ctrl={l_ctrl.item():.4f} s1={l_s1_bc.item():.4f}",
                    flush=True,
                )

        model.encoder.load_state_dict(ema_enc.state_dict())
        a.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "seed": a.seed}, a.out_ckpt)
    else:
        ck = torch.load(a.out_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state"], strict=True)

    h = hashlib.sha256()
    with a.out_ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    sha = h.hexdigest()

    res_dir = evaluate_grid9_scratch_v4(model, a.cleanjepa_root, device, method="direct")
    res_fg = evaluate_grid9_scratch_v4(model, a.cleanjepa_root, device, method="fast_guard")
    res_cem = evaluate_grid9_scratch_v4(model, a.cleanjepa_root, device, method="cem")

    report = {
        "model": a.out_ckpt.stem,
        "seed": a.seed,
        "sha256": sha,
        "from_scratch_zero_pretrained": True,
        "zero_pixel_decoder": True,
        "zero_level_ids": True,
        "non_grid_aligned_tokens": "12x12 (144 tokens vs 9x9 grid)",
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "fiber_v7_scratch_direct": res_dir,
        "fiber_v7_scratch_fast_guard": res_fg,
        "fiber_v7_scratch_cem": res_cem,
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== 100% FROM-SCRATCH 12x12 UNIVERSAL GRID9 v4 (SEED={a.seed}, ZERO PRETRAINED!) ===", flush=True)
    for lbl, r in (("Scratch-v4 Direct", res_dir), ("Scratch-v4 FastGuard", res_fg), ("Scratch-v4 CEM", res_cem)):
        d = r["levels"]
        print(
            f"{lbl:22s} | L0={d['l0']['success_rate']:5.1f} L1={d['l1']['success_rate']:5.1f} "
            f"L2={d['l2']['success_rate']:5.1f} L3={d['l3']['success_rate']:5.1f} "
            f"L4={d['l4']['success_rate']:5.1f} L5={d['l5']['success_rate']:5.1f} | Mean={r['mean_success_rate']:6.2f}%",
            flush=True,
        )
    print(f"Saved {a.report} (sha={sha[:16]})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--grid9-data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--out-ckpt", type=Path, default=Path("models/multimodal/fiber_v7_grid9_scratch_v4_s0.pt"))
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v7/grid9_scratch_v4_s0.json"))
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--steps", type=int, default=4200)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_and_eval(p.parse_args())


if __name__ == "__main__":
    main()
