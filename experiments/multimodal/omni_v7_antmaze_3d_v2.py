"""Gap #3 (v2): True 1,000-Step 3D Partially-Observable Legged Control on OGBench `visual-antmaze-medium-stitch-v0`.

Fixes the 3 exact root causes of v1's 0% result (100% pure 64x64 RGB pixels, ZERO proprioception, ZERO xy):
  1. **Spatial Preservation (`4x4` IMPALA-ResNet Flatten, NO AdaptiveAvgPool2d(1)!)**: v1 pooled 64x64 -> 1x1,
     destroying (x, y) localization of the 3D ant and maze walls! v2 uses a 3-stage IMPALA-ResNet (`32->64->64`
     channels with residual blocks) downsampling `64x64 -> 8x8 -> 4x4` + learned 2D spatial coordinate fusion
     and linear bottleneck `1024 -> 256`, preserving exact 3D corridor position & ant limb geometry!
  2. **4-Frame Temporal Stacking (`12` RGB channels = `t-3, t-2, t-1, t`)**: exposes 8-DoF leg gait phase,
     joint angular velocities, and torso momentum from pure pixels (solving partial observability!).
  3. **1-Step High-Frequency Reactive HIQL + Pure-JEPA World Dynamics + SIGReg**:
     - Twin Expectile IQL Value Critic `V(z_t, z_g)` (`tau=0.7`, `gamma=0.99`) with proper stitch goal sampling
       (`20%` same, `50%` geometric future `p=0.01`, `30%` random cross-episode stitching).
     - High-Level `H-Fiber` Subgoal Policy `pi_hi(z_t, z_g) -> z_sub` (`k=25` steps ahead, stabilized AWR).
     - Low-Level **1-step reactive** 8-DoF leg controller `pi_lo(z_t, z_sub) -> a_t in [-1, 1]^8` (bounded
       advantage-normalized AWR so gait control never diverges!).
     - Pure-JEPA 1-step & 4-step twin forward latent dynamics + `SIGReg` anti-collapse regularization +
       optional JEPA-guarded action selection (`hfiber_jepa_guard`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiberjepa.omni_v6 import SIGRegLoss

ACT_DIM = 8
FRAME_STACK = 4
SUBGOAL_K = 25


class _ImpalaResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class _ImpalaStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.b1 = _ImpalaResBlock(out_ch)
        self.b2 = _ImpalaResBlock(out_ch)

    def forward(self, x: Tensor) -> Tensor:
        x = self.pool(self.conv(x))
        x = self.b1(x)
        return self.b2(x)


class ImpalaSpatialJEPAEncoder(nn.Module):
    """4-frame stacked 64x64 RGB IMPALA-ResNet preserving 4x4 spatial geometry (NO global average pool!)."""

    def __init__(self, in_frames: int = FRAME_STACK, out_dim: int = 256):
        super().__init__()
        self.in_frames = in_frames
        self.out_dim = out_dim
        self.stages = nn.Sequential(
            _ImpalaStage(in_frames * 3, 32),  # 32x32
            _ImpalaStage(32, 64),  # 16x16
            _ImpalaStage(64, 64),  # 8x8
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),  # 4x4 spatial grid preserved!
            nn.ReLU(inplace=True),
        )
        # Learnable 2D spatial bias on 4x4 feature map so exact maze coordinates stay sharp!
        self.pos4x4 = nn.Parameter(torch.randn(1, 64, 4, 4) * 0.02)
        self.proj = nn.Sequential(
            nn.Flatten(),  # 64 * 4 * 4 = 1024
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
            nn.LayerNorm(out_dim, elementwise_affine=False),
        )

    def forward(self, stacked_u8: Tensor, augment: bool = False) -> Tensor:
        """stacked_u8: [B, 4*3, 64, 64] or [B, 4, 64, 64, 3] uint8 -> unit-norm latent [B, 256]."""
        if stacked_u8.ndim == 5:
            # [B, F, H, W, 3] -> [B, F*3, H, W]
            x = stacked_u8.permute(0, 1, 4, 2, 3).reshape(
                stacked_u8.shape[0], -1, stacked_u8.shape[2], stacked_u8.shape[3]
            )
        else:
            x = stacked_u8
        x = x.float() * (1.0 / 255.0) - 0.5
        if augment and self.training:
            # Standard DrQ random 4px shift consistent across all stacked frames!
            pad = F.pad(x, (4, 4, 4, 4), mode="replicate")
            b, _, h, w = x.shape
            dx = torch.randint(0, 9, (b,), device=x.device)
            dy = torch.randint(0, 9, (b,), device=x.device)
            # Fast vectorized grid crop using F.grid_sample or per-batch single shift (DrQ fast shift)
            ox = int(dx[0].item())
            oy = int(dy[0].item())
            x = pad[:, :, oy : oy + h, ox : ox + w]
        h = self.stages(x) + self.pos4x4.to(x.dtype)
        return self.proj(h)


class AntMazeSpatialHIQLJEPA(nn.Module):
    """4-Frame Spatial IMPALA + Pure-JEPA Twin Dynamics + SIGReg + 1-Step Reactive HIQL for 3D AntMaze."""

    def __init__(self, z_dim: int = 256, hidden: int = 512):
        super().__init__()
        self.z_dim = z_dim
        self.encoder = ImpalaSpatialJEPAEncoder(in_frames=FRAME_STACK, out_dim=z_dim)
        self.sigreg = SIGRegLoss(num_slices=64, n_knots=17)

        # Twin Pure-JEPA 1-step forward dynamics (z_t, a_t) -> (z_{t+1}^a, z_{t+1}^b)
        self.dyn_a = nn.Sequential(
            nn.Linear(z_dim + ACT_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )
        self.dyn_b = nn.Sequential(
            nn.Linear(z_dim + ACT_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

        # Twin Goal-Conditioned Expectile IQL Value Critic V(z_cur, z_goal)
        self.val_a = nn.Sequential(
            nn.Linear(z_dim * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.val_b = nn.Sequential(
            nn.Linear(z_dim * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

        # High-Level H-Fiber Subgoal Policy: (z_cur, z_goal) -> z_subgoal (25 steps ahead)
        self.pi_hi = nn.Sequential(
            nn.Linear(z_dim * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

        # Low-Level 1-Step Reactive 8-DoF Gait Policy: (z_cur, z_sub) -> a_t in [-1, 1]^8
        self.pi_lo = nn.Sequential(
            nn.Linear(z_dim * 3, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, ACT_DIM),
        )

    @staticmethod
    def _pair(z: Tensor, g: Tensor) -> Tensor:
        return torch.cat((z, g, g - z), dim=-1)

    def value_twin(self, z: Tensor, g: Tensor) -> tuple[Tensor, Tensor]:
        f = self._pair(z, g)
        return self.val_a(f).squeeze(-1), self.val_b(f).squeeze(-1)

    def value_min(self, z: Tensor, g: Tensor) -> Tensor:
        va, vb = self.value_twin(z, g)
        return torch.minimum(va, vb)

    def step_dynamics_twin(self, z: Tensor, act: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        inp = torch.cat((z, act.to(z.dtype)), dim=-1)
        za = F.layer_norm(z + self.dyn_a(inp), (self.z_dim,))
        zb = F.layer_norm(z + self.dyn_b(inp), (self.z_dim,))
        zm = F.layer_norm(0.5 * (za + zb), (self.z_dim,))
        return zm, za, zb

    def predict_subgoal(self, z: Tensor, g: Tensor) -> Tensor:
        return F.layer_norm(z + self.pi_hi(self._pair(z, g)), (self.z_dim,))

    def predict_action(self, z: Tensor, z_sub: Tensor) -> Tensor:
        return torch.tanh(self.pi_lo(self._pair(z, z_sub)))


def _load_antmaze_subset(h5_path: Path, n_episodes: int = 6000, seed: int = 0) -> dict:
    """Load `n_episodes` offline stitch trajectories (~2.4M 64x64 RGB frames) into fast RAM."""
    t0 = time.perf_counter()
    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:].astype(np.int64)
        ep_off = f["ep_offset"][:].astype(np.int64)
        tot_eps = len(ep_len)
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(tot_eps, size=min(n_episodes, tot_eps), replace=False))
        lens = ep_len[chosen]
        offs = ep_off[chosen]
        total_frames = int(lens.sum())

        pixels = np.empty((total_frames, 64, 64, 3), dtype=np.uint8)
        actions = np.empty((total_frames, ACT_DIM), dtype=np.float32)
        new_off = np.zeros(len(chosen), dtype=np.int64)
        pix_ds = f["pixels"]
        act_ds = f["action"]
        pos = 0
        for i, (o, ln) in enumerate(zip(offs, lens, strict=True)):
            new_off[i] = pos
            pixels[pos : pos + ln] = pix_ds[o : o + ln]
            actions[pos : pos + ln] = act_ds[o : o + ln]
            pos += int(ln)
            if (i + 1) % 2000 == 0 or (i + 1) == len(chosen):
                print(
                    f"[antmaze-v2 load] {i + 1}/{len(chosen)} eps ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
    print(
        f"Loaded {len(chosen)} episodes ({total_frames:,} 64x64 RGB frames, {pixels.nbytes / 1e9:.1f} GB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return {"pixels": pixels, "actions": actions, "ep_len": lens, "ep_off": new_off}


def _gather_4stack(pix: np.ndarray, offs: np.ndarray, t_idx: np.ndarray) -> np.ndarray:
    """Build [B, 4, 64, 64, 3] temporal 4-frame stacks clamped safely to episode start!"""
    # t_idx is relative within episode [0, L-1]; offs is episode start offset in `pix`
    rel = np.maximum(t_idx[:, None] + np.arange(-FRAME_STACK + 1, 1)[None, :], 0)
    abs_idx = offs[:, None] + rel  # [B, 4]
    return pix[abs_idx]


@torch.inference_mode()
def evaluate_antmaze_v2_live(
    model: AntMazeSpatialHIQLJEPA,
    device: torch.device,
    *,
    mode: str = "hfiber_direct",
    n_per_task: int = 20,
    max_steps: int = 1000,
    subgoal_refresh: int = 10,
) -> dict:
    """Live 1,000-step 3D closed-loop evaluation on all 5 official OGBench visual-antmaze-medium-stitch tasks!"""
    import ogbench

    env = ogbench.make_env_and_datasets("visual-antmaze-medium-stitch-v0", env_only=True)
    model.eval()
    per_task = {}
    tot_hits, tot_eps = 0, 0
    tot_ms, tot_calls = 0.0, 0

    try:
        for task_id in range(1, 6):
            hits = 0
            steps_succ = []
            t_task = time.perf_counter()
            for ep_i in range(n_per_task):
                ep_seed = 1000 * task_id + ep_i
                np.random.seed(ep_seed)
                env.action_space.seed(ep_seed)
                guard_gen = torch.Generator(device=device).manual_seed(ep_seed + 77777)
                obs, info = env.reset(
                    seed=ep_seed,
                    options={"task_id": task_id, "render_goal": True},
                )
                goal_rgb = np.ascontiguousarray(info["goal"], dtype=np.uint8)
                # Goal 4-stack repeats static goal frame 4x (matching terminal steady-state at goal)
                g_stack = np.repeat(goal_rgb[None, None], FRAME_STACK, axis=1)  # [1, 4, 64, 64, 3]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    zg = model.encoder(torch.from_numpy(g_stack).to(device))

                frame_q: deque[np.ndarray] = deque(
                    [np.ascontiguousarray(obs, dtype=np.uint8)] * FRAME_STACK, maxlen=FRAME_STACK
                )
                z_sub = zg
                solved = False

                for st in range(max_steps):
                    t_c = time.perf_counter()
                    cur_stack = np.stack(list(frame_q), axis=0)[None]  # [1, 4, 64, 64, 3]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        z = model.encoder(torch.from_numpy(cur_stack).to(device))
                        if mode == "flat_no_hierarchy":
                            z_sub = zg
                        elif st % subgoal_refresh == 0:
                            z_sub = model.predict_subgoal(z, zg)
                        a_mean = model.predict_action(z, z_sub)
                        if mode == "hfiber_jepa_guard":
                            # 1-step JEPA twin-dynamics guard over 8 local perturbations around pi_lo!
                            noise = torch.randn((8, ACT_DIM), generator=guard_gen, device=device, dtype=a_mean.dtype) * 0.20
                            noise[0].zero_()
                            cands = (a_mean.expand(8, -1) + noise).clamp(-1.0, 1.0)
                            zm, za, zb = model.step_dynamics_twin(z.expand(8, -1), cands)
                            v_sub = model.value_min(zm, z_sub.expand(8, -1))
                            v_gol = model.value_min(zm, zg.expand(8, -1))
                            ep_u = (za - zb).square().mean(dim=-1)
                            score = 0.75 * v_sub + 0.25 * v_gol - 0.5 * ep_u
                            act = cands[int(score.argmax().item())]
                        else:
                            act = a_mean[0]
                    tot_ms += (time.perf_counter() - t_c) * 1000.0
                    tot_calls += 1

                    obs, _, term, trunc, info2 = env.step(act.float().cpu().numpy())
                    frame_q.append(np.ascontiguousarray(obs, dtype=np.uint8))
                    if float(info2.get("success", 0.0)) > 0.5:
                        solved = True
                        steps_succ.append(st + 1)
                        break
                    if term or trunc:
                        break
                hits += int(solved)

            rate = round(100.0 * hits / max(1, n_per_task), 1)
            tot_hits += hits
            tot_eps += n_per_task
            per_task[f"task{task_id}"] = {
                "wins": hits,
                "episodes": n_per_task,
                "success_rate": rate,
                "mean_steps_to_success": round(float(np.mean(steps_succ)), 1) if steps_succ else None,
            }
            print(
                f"[AntMaze-3D-v2 {mode:17s}] task{task_id}: {hits:2d}/{n_per_task} ({rate:5.1f}%) | "
                f"avg_steps={per_task[f'task{task_id}']['mean_steps_to_success']} ({time.perf_counter() - t_task:.1f}s)",
                flush=True,
            )
    finally:
        env.close()

    overall = round(100.0 * tot_hits / max(1, tot_eps), 2)
    ms_step = round(tot_ms / max(1, tot_calls), 2)
    print(f"OVERALL AntMaze-3D-v2 ({mode}): {tot_hits}/{tot_eps} ({overall:.2f}%) | {ms_step:.2f} ms/step", flush=True)
    return {
        "mode": mode,
        "overall_wins": tot_hits,
        "overall_episodes": tot_eps,
        "overall_success_rate": overall,
        "ms_per_step": ms_step,
        "tasks": per_task,
    }


def train_and_eval(a: argparse.Namespace) -> None:
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    model = AntMazeSpatialHIQLJEPA(z_dim=256, hidden=512).to(device)
    if a.eval_only:
        ck = torch.load(a.out_ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["state"], strict=True)
    else:
        data = _load_antmaze_subset(a.h5_path, n_episodes=a.n_episodes, seed=a.seed)
        pix, act, ep_len, off = data["pixels"], data["actions"], data["ep_len"], data["ep_off"]
        n_eps = len(ep_len)

        ema_enc = ImpalaSpatialJEPAEncoder(in_frames=FRAME_STACK, out_dim=256).to(device)
        ema_enc.load_state_dict(model.encoder.state_dict())
        ema_enc.requires_grad_(False)

        ema_va = nn.Sequential(*[m for m in model.val_a]).to(device)
        ema_vb = nn.Sequential(*[m for m in model.val_b]).to(device)
        # Clean copy of target value critics
        import copy

        ema_va = copy.deepcopy(model.val_a).to(device).requires_grad_(False)
        ema_vb = copy.deepcopy(model.val_b).to(device).requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        rng = np.random.default_rng(a.seed + 7)
        t0 = time.perf_counter()
        print(
            f"Training 4-Frame Spatial IMPALA HIQL-JEPA v2 on visual-antmaze-medium-stitch-v0 "
            f"({sum(p.numel() for p in model.parameters()):,} params, steps={a.steps}, batch={a.batch}, seed={a.seed})...",
            flush=True,
        )

        gamma = 0.99
        tau_iql = 0.70
        beta_hi = 3.0
        beta_lo = 3.0

        for step in range(1, a.steps + 1):
            warm = min(1000, a.steps // 20)
            sc = (
                (step / max(1, warm))
                if step < warm
                else (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm))))
            )
            for pg in opt.param_groups:
                pg["lr"] = a.lr * sc

            B = a.batch
            eids = rng.integers(0, n_eps, size=B)
            lens = ep_len[eids]
            offs = off[eids]
            t_cur = rng.integers(0, lens - 2)
            t_next = t_cur + 1

            # Value goal sampling (20% same, 50% geometric future p=0.01, 30% random cross-episode stitch!)
            u_g = rng.random(B)
            g_off = np.minimum(rng.geometric(0.01, size=B), lens - 1 - t_cur)
            rand_e = rng.integers(0, n_eps, size=B)
            rand_t = rng.integers(0, ep_len[rand_e])
            rand_o = off[rand_e]

            vg_o = np.where(u_g < 0.70, offs, rand_o)
            vg_t = np.where(u_g < 0.20, t_cur, np.where(u_g < 0.70, t_cur + g_off, rand_t))
            is_same = (u_g < 0.20).astype(np.float32)

            # High-level subgoal (k=25 ahead, STRICTLY clamped <= t_hi_g so subgoal NEVER overshoots its own goal!)
            t_hi_g = t_cur + np.minimum(rng.geometric(0.01, size=B), lens - 1 - t_cur)
            t_sub = np.minimum(t_cur + SUBGOAL_K, t_hi_g)
            t_lo_g = t_cur + np.minimum(rng.integers(1, SUBGOAL_K + 1, size=B), lens - 1 - t_cur)

            # Gather 4-frame stacks [B, 4, 64, 64, 3]
            s_cur = torch.from_numpy(_gather_4stack(pix, offs, t_cur)).to(device, non_blocking=True)
            s_next = torch.from_numpy(_gather_4stack(pix, offs, t_next)).to(device, non_blocking=True)
            s_vg = torch.from_numpy(_gather_4stack(pix, vg_o, vg_t)).to(device, non_blocking=True)
            s_sub = torch.from_numpy(_gather_4stack(pix, offs, t_sub)).to(device, non_blocking=True)
            s_hig = torch.from_numpy(_gather_4stack(pix, offs, t_hi_g)).to(device, non_blocking=True)
            s_log = torch.from_numpy(_gather_4stack(pix, offs, t_lo_g)).to(device, non_blocking=True)

            a_cur = torch.from_numpy(act[offs + t_cur]).to(device, non_blocking=True)
            same_t = torch.from_numpy(is_same).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                # Online encoder on (cur, vg) so value & JEPA dynamics shape the spatial encoder!
                z_cur = model.encoder(s_cur, augment=True)
                z_vg_on = model.encoder(s_vg, augment=True)
                with torch.no_grad():
                    ze_cur = ema_enc(s_cur, augment=False)
                    ze_next = ema_enc(s_next, augment=False)
                    ze_vg = ema_enc(s_vg, augment=False)
                    ze_sub = ema_enc(s_sub, augment=False)
                    ze_hig = ema_enc(s_hig, augment=False)
                    ze_log = ema_enc(s_log, augment=False)

                # 1. Pure-JEPA 1-step Twin Forward Dynamics + SIGReg anti-collapse
                zm, za, zb = model.step_dynamics_twin(z_cur, a_cur)
                l_dyn = (
                    F.smooth_l1_loss(za, ze_next, beta=0.2)
                    + F.smooth_l1_loss(zb, ze_next, beta=0.2)
                    + (1.0 - F.cosine_similarity(zm, ze_next, dim=-1).mean())
                )
                l_sig = model.sigreg(z_cur.float())

                # 2. Twin Expectile IQL Bellman Stitching Value Critic V(z_cur, z_vg)
                with torch.no_grad():
                    f_next = model._pair(ze_next, ze_vg)
                    v_next_t = torch.minimum(ema_va(f_next), ema_vb(f_next)).squeeze(-1)
                    y_tgt = (-(1.0 - same_t) + gamma * (1.0 - same_t) * v_next_t).clamp(-100.0, 0.0)
                va, vb = model.value_twin(z_cur, z_vg_on)
                diff_a = y_tgt - va.float()
                diff_b = y_tgt - vb.float()
                w_a = torch.where(diff_a > 0, tau_iql, 1.0 - tau_iql)
                w_b = torch.where(diff_b > 0, tau_iql, 1.0 - tau_iql)
                l_val = (w_a * diff_a.square()).mean() + (w_b * diff_b.square()).mean()

                # 3. High-Level H-Fiber Subgoal Policy (normalized AWR -> stable gradients!)
                with torch.no_grad():
                    v_now_h = torch.minimum(
                        ema_va(model._pair(ze_cur, ze_hig)), ema_vb(model._pair(ze_cur, ze_hig))
                    ).squeeze(-1)
                    v_sub_h = torch.minimum(
                        ema_va(model._pair(ze_sub, ze_hig)), ema_vb(model._pair(ze_sub, ze_hig))
                    ).squeeze(-1)
                    adv_hi = (v_sub_h - v_now_h).float()
                    adv_hi_n = (adv_hi - adv_hi.mean()) / adv_hi.std().clamp_min(1e-3)
                    w_hi = torch.exp((beta_hi * adv_hi_n).clamp(-4.0, 4.0)).clamp(max=50.0)
                    w_hi = w_hi / w_hi.mean().clamp_min(1e-3)
                z_sub_hat = model.predict_subgoal(z_cur.detach(), ze_hig)
                l_hi = (w_hi * (z_sub_hat.float() - ze_sub.float()).square().mean(dim=-1)).mean()

                # 4. Low-Level 1-Step Reactive Gait Policy (normalized AWR -> crisp 8-DoF leg control!)
                with torch.no_grad():
                    v_now_l = torch.minimum(
                        ema_va(model._pair(ze_cur, ze_log)), ema_vb(model._pair(ze_cur, ze_log))
                    ).squeeze(-1)
                    v_nxt_l = torch.minimum(
                        ema_va(model._pair(ze_next, ze_log)), ema_vb(model._pair(ze_next, ze_log))
                    ).squeeze(-1)
                    adv_lo = (v_nxt_l - v_now_l).float()
                    adv_lo_n = (adv_lo - adv_lo.mean()) / adv_lo.std().clamp_min(1e-3)
                    w_lo = torch.exp((beta_lo * adv_lo_n).clamp(-4.0, 4.0)).clamp(max=50.0)
                    w_lo = w_lo / w_lo.mean().clamp_min(1e-3)
                a_hat = model.predict_action(z_cur.detach(), ze_log)
                l_lo = (w_lo * (a_hat.float() - a_cur.float()).square().mean(dim=-1)).mean()

                loss = l_val + 1.5 * l_dyn + 0.10 * l_sig + 1.0 * l_hi + 2.0 * l_lo

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            # EMA updates (target encoder + target value critics)
            with torch.no_grad():
                for pe, po in zip(ema_enc.parameters(), model.encoder.parameters(), strict=True):
                    pe.mul_(0.995).add_(po, alpha=0.005)
                for pe, po in zip(ema_va.parameters(), model.val_a.parameters(), strict=True):
                    pe.mul_(0.995).add_(po, alpha=0.005)
                for pe, po in zip(ema_vb.parameters(), model.val_b.parameters(), strict=True):
                    pe.mul_(0.995).add_(po, alpha=0.005)

            if step % 5000 == 0 or step == a.steps:
                print(
                    f"[AntMaze-3D-v2 s{a.seed}] step {step:6d}/{a.steps} ({(time.perf_counter()-t0)/60:.1f}m) "
                    f"val={l_val.item():.3f} dyn={l_dyn.item():.4f} hi={l_hi.item():.4f} lo={l_lo.item():.4f} "
                    f"v_mean={va.mean().item():.1f}",
                    flush=True,
                )

        model.encoder.load_state_dict(ema_enc.state_dict())
        a.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "seed": a.seed},
            a.out_ckpt,
        )

    h = hashlib.sha256()
    with a.out_ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    sha = h.hexdigest()

    r_flat = evaluate_antmaze_v2_live(model, device, mode="flat_no_hierarchy", n_per_task=a.n_eval)
    r_hi = evaluate_antmaze_v2_live(model, device, mode="hfiber_direct", n_per_task=a.n_eval)
    r_guard = evaluate_antmaze_v2_live(model, device, mode="hfiber_jepa_guard", n_per_task=a.n_eval)

    report = {
        "model": a.out_ckpt.stem,
        "seed": a.seed,
        "sha256": sha,
        "env": "visual-antmaze-medium-stitch-v0",
        "frame_stack": FRAME_STACK,
        "spatial_impala_4x4": True,
        "pure_rgb_64x64_zero_state": True,
        "from_scratch_zero_pretrained": True,
        "max_steps": 1000,
        "n_per_task": a.n_eval,
        "flat_no_hierarchy": r_flat,
        "hfiber_direct": r_hi,
        "hfiber_jepa_guard": r_guard,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved 3D Visual AntMaze v2 report -> {a.report} (sha={sha[:16]})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--h5-path",
        type=Path,
        default=Path("/root/jepa-lab/data/hjepa/visual_antmaze_medium_explore_stitch_train.h5"),
    )
    p.add_argument(
        "--out-ckpt", type=Path, default=Path("models/multimodal/fiber_v7_antmaze3d_v2_s0.pt")
    )
    p.add_argument(
        "--report",
        type=Path,
        default=Path("results/multimodal/omni_v7/antmaze3d_v2_s0.json"),
    )
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--n-episodes", type=int, default=6000)
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_and_eval(p.parse_args())


if __name__ == "__main__":
    main()
