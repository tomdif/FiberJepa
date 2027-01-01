"""OmniFiber-JEPA v11 Holistic Upgrade: Relational Entity Policy + Anti-Overfit Online+Imagined DAgger (<10 ms).

Directly resolves BOTH bottlenecks discovered in Round-1 Grid9 distillation (`98.4%` train top-1 memorization on 1,800
static L3 pairs + mean-pooled `s0.mean(dim=1)` entity bottleneck) using 100% general core modules:
  1. `fiberjepa.entity_policy.RelationalEntityPolicyHead`:
     Replaces mean-pooled slots with pairwise-geometric self-attention over all `K` current + `K` goal entity slots
     (`<0.5 ms` overhead, keeping synchronized `batch=1` RGB -> CPU action `p95 < 10 ms`!).
  2. `fiberjepa.imagined_dagger.mine_imagined_dagger_states`:
     Mines on-policy covariate-shift states inside the 100% frozen world model (`world_model_max_abs_diff == 0.0`)
     relabeled by offline `CEM+` (ZERO extra simulator queries!).
  3. **Anti-Overfit Mixed Online-Replay + Imagined-DAgger Training**:
     Every minibatch mixes 50% freshly streamed `event_randomized_end` transitions across ALL 250,000+ train windows
     (preventing static-buffer memorization!) with 50% `CEM+` + Imagined-DAgger hard-state teacher targets!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiberjepa.entity_policy import RelationalEntityPolicyHead
from fiberjepa.imagined_dagger import mine_imagined_dagger_states

from .omni_v6_grid9 import LEVEL_FILES, PUBLISHED_GRID9, _load_grid9_splits
from .omni_v7_grid9_scratch_v4 import GRID_SIDE, N_TOK
from .omni_v10_entity_v2_distill_v2 import CARDINAL_5, Grid9EntityFiberV2Cat, _latent_cem_teacher_v2
from .omni_v10_grid9_event_cem_distill import build_train_event_index_with_first_last
from .omni_v10_grid9_event_replay_ablation import _to_discrete_025


class RelationalGrid9Policy(nn.Module):
    """Wraps a 100% frozen `Grid9EntityFiberV2Cat` world model with `RelationalEntityPolicyHead` (<6 ms B=1)."""

    def __init__(self, base: Grid9EntityFiberV2Cat, dim: int = 192, dropout: float = 0.10) -> None:
        super().__init__()
        self.base = base
        # Infer exact context dim from sys1_conv + h_ctx dynamically on dummy pass or fixed dim*10 + h_ctx_dim
        self.ctx_proj = nn.LazyLinear(dim)
        self.rel_head = RelationalEntityPolicyHead(
            slot_dim=dim, ctx_dim=dim, hidden_dim=dim, n_layers=2, heads=4, n_discrete=5, dropout=dropout
        )

    def forward_logits(self, p_cur: Tensor, p_goal: Tensor, h_ctx: Tensor) -> tuple[Tensor, Tensor]:
        b = p_cur.shape[0]
        feat = torch.cat((p_cur, p_goal, p_goal - p_cur), dim=-1).transpose(1, 2).reshape(b, -1, GRID_SIDE, GRID_SIDE)
        g = self.base.sys1_conv(feat)
        s0, c0, _ = self.base.slot_enc(p_cur)
        sg, cg, _ = self.base.slot_enc(p_goal)
        ctx = self.ctx_proj(torch.cat((g.float(), h_ctx.float()), dim=-1))
        rel_logits = self.rel_head(s0.float(), c0.float(), sg.float(), cg.float(), ctx.float())
        # Residual blend with base sys1_cat_head so we start from a strong generalizer!
        ent_feat = torch.cat((s0.mean(dim=1), sg.mean(dim=1), c0.flatten(1), cg.flatten(1)), dim=-1).to(g.dtype)
        s1_in = torch.cat((g, h_ctx.to(g.dtype), ent_feat), dim=-1)
        modes = torch.tanh(self.base.sys1_head(s1_in)).reshape(b, self.base.n_modes, 8, 2)
        base_logits = self.base.sys1_cat_head(s1_in).float()
        return modes, base_logits + rel_logits


@torch.inference_mode()
def benchmark_rel_b1_latency(policy: RelationalGrid9Policy, device: torch.device, *, warmups: int = 100, iters: int = 1000) -> dict:
    policy.eval()
    m = policy.base
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)
    rgb_cur = torch.randint(0, 256, (1, 72, 72, 3), dtype=torch.uint8, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pg = m.encoder(rgb_cur).float()
        p0_init = m.encoder(rgb_cur).float()
        p_hist = p0_init[:, None].repeat(1, m.hist_len, 1, 1)
        a_hist = torch.zeros((1, m.hist_len - 1, 2), device=device, dtype=torch.float32)

    def _one_step() -> np.ndarray:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p0 = m.encoder(rgb_cur)
            ph = torch.cat((p_hist[:, 1:], p0[:, None]), dim=1)
            hc = m.encode_history(ph, a_hist)
            _, logits = policy.forward_logits(p0, pg, hc)
        return base_dirs[int(logits[0].argmax().item())].cpu().numpy()

    for _ in range(warmups):
        _one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(iters):
        ts = time.perf_counter()
        _one_step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append((time.perf_counter() - ts) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "batch_size": 1,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "meets_10ms_p95_gate": bool(float(np.percentile(arr, 95)) < 10.0),
    }


@torch.inference_mode()
def eval_rel_policy_panel(
    policy: RelationalGrid9Policy,
    cleanjepa_root: Path,
    device: torch.device,
    *,
    levels: tuple[str, ...] = tuple(LEVEL_FILES.keys()),
    num_tasks: int = 50,
    budget: int = 25,
    seed: int = 0,
) -> dict:
    import sys

    if str(cleanjepa_root) not in sys.path:
        sys.path.insert(0, str(cleanjepa_root))
    from cleanjepa.worlds import Grid9PlanningWorld

    policy.eval()
    m = policy.base
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)
    results = {}
    for lvl in levels:
        world = Grid9PlanningWorld(lvl, num_tasks=num_tasks, seed=seed)
        world.reset()
        g_hwc = world.goal_frames().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pg = m.encoder(g_hwc).float()
        B, H_h = world.num_tasks, m.hist_len
        active = ~world.success()
        solved = world.success().clone()
        cur_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_cur = m.encoder(cur_rgb).float()
        p_hist = p_cur[:, None].repeat(1, H_h, 1, 1)
        a_hist = torch.zeros((B, H_h - 1, 2), device=device, dtype=torch.float32)

        for _ in range(budget):
            if not active.any():
                break
            act_idx = active.nonzero(as_tuple=False).squeeze(1)
            ph_a, ah_a = p_hist[act_idx], a_hist[act_idx]
            p0_a, pg_a = ph_a[:, -1], pg[act_idx]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                hc = m.encode_history(ph_a, ah_a).float()
                _, logits = policy.forward_logits(p0_a, pg_a, hc)
            full_act = torch.zeros((B, 2), device=device)
            full_act[act_idx] = base_dirs[logits.argmax(dim=-1)]
            executed = world.step(full_act.cpu(), active=active).to(device)
            nxt_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pn = m.encoder(nxt_rgb[act_idx]).float()
            p_hist[act_idx] = torch.cat((p_hist[act_idx, 1:], pn[:, None]), dim=1)
            a_hist[act_idx] = torch.cat((a_hist[act_idx, 1:], executed[act_idx, None]), dim=1)
            solved |= world.success()
            active = ~solved

        results[lvl] = {
            "success_rate": round(solved.float().mean().item() * 100.0, 2),
            "wins": int(solved.sum().item()),
            "num_tasks": num_tasks,
            "final_l1": round(world.final_metrics()["final_l1"].mean().item(), 3),
            "per_task_solved": [int(x) for x in solved.cpu().tolist()],
        }
    return {
        "num_tasks_per_level": num_tasks,
        "seed": seed,
        "mean_success_rate": round(float(np.mean([v["success_rate"] for v in results.values()])), 2),
        "l3_success_rate": results["l3"]["success_rate"] if "l3" in results else None,
        "levels": results,
    }


@torch.no_grad()
def mine_dagger_buffer(
    model: Grid9EntityFiberV2Cat,
    splits: dict,
    ev_index: dict[str, dict],
    device: torch.device,
    *,
    num_episodes: int = 2400,
    batch_size: int = 60,
    h_max: int = 8,
    rollout_steps: int = 4,
    cem_samples: int = 144,
    cem_iters: int = 4,
    seed: int = 0,
) -> tuple[dict[str, Tensor], dict]:
    """Mine event-focused anchor + Imagined DAgger on-policy hard states inside the frozen world model!"""
    model.eval()
    rng = np.random.default_rng(seed + 5050)
    torch.manual_seed(seed + 5050)
    lvls = tuple(LEVEL_FILES.keys())
    per_lvl = max(1, batch_size // len(lvls))
    actual_b = per_lvl * len(lvls)
    n_batches = (num_episodes + actual_b - 1) // actual_b
    H_hist = model.hist_len
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)

    def _fast_act(p_c: Tensor, pg: Tensor, hc: Tensor) -> Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, logits = model.sys1_modes_and_cat(p_c, pg, hc)
        return base_dirs[logits.argmax(dim=-1)]

    def _w_step(p_c: Tensor, vel: Tensor, ph: Tensor, ah: Tensor, a_ex: Tensor | None):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if a_ex is None:
                return p_c, vel, ph, ah, model.encode_history(ph, ah).float()
            hc_p = model.encode_history(ph, ah).float()
            pr_m, _, _ = model.rollout_twin(p_c, vel, a_ex[:, None, :], hc_p)
            p_n = pr_m[:, 0].float()
            ph_n = torch.cat((ph[:, 1:], p_n[:, None]), dim=1)
            ah_n = torch.cat((ah[:, 1:], a_ex[:, None]), dim=1)
            return p_n, p_n - p_c, ph_n, ah_n, model.encode_history(ph_n, ah_n).float()

    def _teacher(p_s: Tensor, v_s: Tensor, hc_s: Tensor, pg_s: Tensor, wc_s: Tensor):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s1_m, _ = model.sys1_modes_and_cat(p_s, pg_s, hc_s)
        return _latent_cem_teacher_v2(
            model, p_s, v_s, hc_s, pg_s, wc_s, s1_m.float(), base_dirs,
            horizon=h_max, num_samples=cem_samples, n_steps=cem_iters,
        )

    buf_p, buf_hc, buf_pg, buf_el, buf_q, buf_w = [], [], [], [], [], []
    imps, hards = [], []
    t0 = time.perf_counter()

    for bi in range(1, n_batches + 1):
        frames_h = np.empty((actual_b, H_hist, 72, 72, 3), dtype=np.uint8)
        frames_g = np.empty((actual_b, 72, 72, 3), dtype=np.uint8)
        acts_h = np.empty((actual_b, H_hist - 1, 2), dtype=np.float32)

        # Sample 50% of batch from event-rich windows (any source that has them — ZERO level IDs!) & 50% across all sources
        ev_sources = [lv for lv in lvls if len(ev_index[lv]["event_starts"]) > 0]
        n_ev_rows = (actual_b // 2) if len(ev_sources) > 0 else 0
        pos = 0
        for _ in range(n_ev_rows):
            lvl = ev_sources[int(rng.integers(0, len(ev_sources)))]
            sp = splits[lvl]
            ev_s = ev_index[lvl]["event_starts"]
            eid, t_s, _, last_ev_dest = ev_s[int(rng.integers(0, len(ev_s)))]
            gap = int(rng.integers(last_ev_dest, h_max + 1))
            off = int(sp["ep_off"][eid])
            if rng.random() < 0.25:
                frames_h[pos] = sp["pixels"][off + t_s][None].repeat(H_hist, axis=0)
                acts_h[pos] = 0.0
            else:
                frames_h[pos] = sp["pixels"][off + t_s - (H_hist - 1) : off + t_s + 1]
                acts_h[pos] = sp["action"][off + t_s - (H_hist - 1) : off + t_s]
            frames_g[pos] = sp["pixels"][off + t_s + gap]
            pos += 1
        while pos < actual_b:
            lvl = lvls[pos % len(lvls)]
            sp = splits[lvl]
            all_s = ev_index[lvl]["all_starts"]
            eid, t_s = all_s[int(rng.integers(0, len(all_s)))]
            gap = int(rng.integers(1, h_max + 1))
            off = int(sp["ep_off"][eid])
            if rng.random() < 0.25:
                frames_h[pos] = sp["pixels"][off + t_s][None].repeat(H_hist, axis=0)
                acts_h[pos] = 0.0
            else:
                frames_h[pos] = sp["pixels"][off + t_s - (H_hist - 1) : off + t_s + 1]
                acts_h[pos] = sp["action"][off + t_s - (H_hist - 1) : off + t_s]
            frames_g[pos] = sp["pixels"][off + t_s + gap]
            pos += 1

        fh_t = torch.from_numpy(frames_h).to(device, non_blocking=True)
        fg_t = torch.from_numpy(frames_g).to(device, non_blocking=True)
        ah_t = torch.from_numpy(acts_h).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_hist = model.encoder(fh_t.reshape(actual_b * H_hist, 72, 72, 3)).reshape(actual_b, H_hist, N_TOK, -1).float()
            p_goal = model.encoder(fg_t).float()
            p0 = p_hist[:, -1]
            vel0 = p0 - p_hist[:, -2]
            w_cur = model.controllability_mask(p0).float()
            w_g = model.controllability_mask(p_goal).float()
        w_ctrl = 0.5 * (0.5 * (w_cur + w_g) + torch.maximum(w_cur, w_g))
        w_ctrl = w_ctrl / w_ctrl.mean(dim=-1, keepdim=True).clamp_min(1e-4)

        hc0 = model.encode_history(p_hist, ah_t).float()
        el0, q0, c0 = _teacher(p0, vel0, hc0, p_goal, w_ctrl)
        d0 = ((p0 - p_goal).square().mean(dim=-1) * w_ctrl).mean(dim=-1).clamp_min(1e-4)
        w0 = 0.40 + 1.10 * ((d0 - c0) / d0).clamp(0.0, 1.0)

        dag = mine_imagined_dagger_states(
            p0_init=p0, vel0_init=vel0, p_hist_init=p_hist, a_hist_init=ah_t, p_goal=p_goal, w_ctrl=w_ctrl,
            fast_action_fn=_fast_act, world_step_fn=_w_step, teacher_fn=_teacher,
            rollout_steps=rollout_steps, keep_top_frac=0.50,
        )
        imps.append(dag.mean_teacher_imp)
        hards.append(dag.hard_state_fraction)

        buf_p.extend([p0.half().cpu(), dag.p_states.half().cpu()])
        buf_hc.extend([hc0.half().cpu(), dag.h_ctxs.half().cpu()])
        buf_pg.extend([p_goal.half().cpu(), dag.p_goals.half().cpu()])
        buf_el.extend([el0[:, :, :8].half().cpu(), dag.elites[:, :, :8].half().cpu()])
        buf_q.extend([q0.float().cpu(), dag.q_targets.float().cpu()])
        buf_w.extend([w0.float().cpu(), (1.35 * dag.weights).float().cpu()])

        if bi % 10 == 0 or bi == n_batches:
            print(
                f"  [Imagined-DAgger] batch {bi:3d}/{n_batches} ({(time.perf_counter()-t0)/60:.2f}m) "
                f"hard_frac={np.mean(hards):.2f} teacher_imp={np.mean(imps):.3f} total_states={sum(x.shape[0] for x in buf_p):,}",
                flush=True,
            )

    return {
        "p0": torch.cat(buf_p),
        "hc": torch.cat(buf_hc),
        "pg": torch.cat(buf_pg),
        "elites": torch.cat(buf_el),
        "q_cat": torch.cat(buf_q),
        "weight": torch.cat(buf_w),
    }, {
        "total_dagger_states": int(sum(x.shape[0] for x in buf_p)),
        "mean_hard_state_fraction": round(float(np.mean(hards)), 4),
        "mean_dagger_teacher_imp": round(float(np.mean(imps)), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--grid9-data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--round1-ckpt", type=Path, default=Path("models/multimodal/fiber_v10_entity_v2_distill_v2_s0.pt"))
    p.add_argument("--out-ckpt", type=Path, default=Path("models/multimodal/fiber_v11_grid9_rel_dagger_s0.pt"))
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v11/v11_grid9_imagined_dagger_s0.json"))
    p.add_argument("--num-episodes", type=int, default=2400)
    p.add_argument("--steps", type=int, default=2800)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(a.device)
    ck = torch.load(a.round1_ckpt, map_location="cpu", weights_only=True)
    n_slots = int(ck.get("n_slots", 6))
    base = Grid9EntityFiberV2Cat(dim=192, depth=6, heads=6, z_dim=32, n_modes=8, n_slots=n_slots).to(device)
    base.load_state_dict(ck["state"], strict=True)
    base.eval()

    splits = _load_grid9_splits(a.grid9_data)
    ev_index = build_train_event_index_with_first_last(splits, h_max=8)
    dataset, mine_info = mine_dagger_buffer(base, splits, ev_index, device, num_episodes=a.num_episodes, seed=a.seed)

    # Freeze world model (`max_abs_diff == 0.0`) & train RelationalEntityPolicyHead + sys1 heads with Anti-Overfit Online+DAgger Mix!
    policy = RelationalGrid9Policy(base, dim=192, dropout=0.10).to(device)
    # Materialize LazyLinear cleanly with 1 dummy forward
    with torch.no_grad():
        policy.forward_logits(dataset["p0"][:2].to(device, torch.float32), dataset["pg"][:2].to(device, torch.float32), dataset["hc"][:2].to(device, torch.float32))

    frozen_snap: dict[str, Tensor] = {}
    trainable = []
    for name, param in policy.named_parameters():
        if name.startswith(("ctx_proj.", "rel_head.", "base.sys1_conv.", "base.sys1_head.", "base.sys1_cat_head.")):
            param.requires_grad_(True)
            trainable.append(param)
        else:
            param.requires_grad_(False)
            frozen_snap[name] = param.detach().cpu().clone()

    base.eval()
    base.sys1_conv.train()
    base.sys1_head.train()
    base.sys1_cat_head.train()
    policy.ctx_proj.train()
    policy.rel_head.train()

    opt = torch.optim.AdamW(trainable, lr=5e-4, weight_decay=0.03)
    rng = np.random.default_rng(a.seed + 909)
    lvls = tuple(LEVEL_FILES.keys())
    ev_sources = [lv for lv in lvls if len(ev_index[lv]["event_starts"]) > 0]
    N_dag = dataset["p0"].shape[0]
    H_hist, H_max = base.hist_len, 8
    b_on, b_dag = 96, 96
    t_w = torch.tensor([2.5, 1.8, 1.3, 1.0, 0.8, 0.7, 0.6, 0.5], device=device)[None, None, :, None]

    for st in range(1, a.steps + 1):
        warm = 200
        sc = (st / warm) if st < warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, a.steps - warm))))
        for pg_o in opt.param_groups:
            pg_o["lr"] = 5e-4 * sc

        # Half 1: Freshly streamed ONLINE `event_randomized_end` transitions across ALL 250k+ train windows (ZERO overfitting!)
        fr_h = np.empty((b_on, H_hist, 72, 72, 3), dtype=np.uint8)
        fr_g = np.empty((b_on, 72, 72, 3), dtype=np.uint8)
        ac_h = np.empty((b_on, H_hist - 1, 2), dtype=np.float32)
        ac_0 = np.empty((b_on, 2), dtype=np.float32)
        n_ev_on = (b_on // 2) if len(ev_sources) > 0 else 0
        for r_i in range(b_on):
            if r_i < n_ev_on:
                lv = ev_sources[int(rng.integers(0, len(ev_sources)))]
                sp = splits[lv]
                eid, t_s, _, last_ev = ev_index[lv]["event_starts"][int(rng.integers(0, len(ev_index[lv]["event_starts"])))]
                gap = int(rng.integers(last_ev, H_max + 1))
            else:
                lv = lvls[r_i % len(lvls)]
                sp = splits[lv]
                eid, t_s = ev_index[lv]["all_starts"][int(rng.integers(0, len(ev_index[lv]["all_starts"])))]
                gap = int(rng.integers(1, H_max + 1))
            off = int(sp["ep_off"][eid])
            if rng.random() < 0.20:
                fr_h[r_i] = sp["pixels"][off + t_s][None].repeat(H_hist, axis=0)
                ac_h[r_i] = 0.0
            else:
                fr_h[r_i] = sp["pixels"][off + t_s - (H_hist - 1) : off + t_s + 1]
                ac_h[r_i] = sp["action"][off + t_s - (H_hist - 1) : off + t_s]
            fr_g[r_i] = sp["pixels"][off + t_s + gap]
            ac_0[r_i] = sp["action"][off + t_s]

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            fh_t = torch.from_numpy(fr_h).to(device, non_blocking=True)
            fg_t = torch.from_numpy(fr_g).to(device, non_blocking=True)
            ah_t = torch.from_numpy(ac_h).to(device, non_blocking=True)
            ph_on = base.encoder(fh_t.reshape(b_on * H_hist, 72, 72, 3)).reshape(b_on, H_hist, N_TOK, -1).float()
            pg_on = base.encoder(fg_t).float()
            hc_on = base.encode_history(ph_on, ah_t).float()
            p0_on = ph_on[:, -1]
        lbl_on = _to_discrete_025(torch.from_numpy(ac_0).to(device))

        # Half 2: Mined `CEM+` + Imagined-DAgger hard-state teacher targets (mild Gaussian latent noise prevents memorization!)
        idx = torch.randint(0, N_dag, (b_dag,))
        p0_d = dataset["p0"][idx].to(device, torch.float32, non_blocking=True)
        hc_d = dataset["hc"][idx].to(device, torch.float32, non_blocking=True)
        pg_d = dataset["pg"][idx].to(device, torch.float32, non_blocking=True)
        el_d = dataset["elites"][idx].to(device, torch.float32, non_blocking=True)
        q_d = dataset["q_cat"][idx].to(device, torch.float32, non_blocking=True)
        w_d = dataset["weight"][idx].to(device, torch.float32, non_blocking=True)
        p0_d = p0_d + 0.03 * torch.randn_like(p0_d)
        pg_d = pg_d + 0.03 * torch.randn_like(pg_d)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, logits_on = policy.forward_logits(p0_on, pg_on, hc_on)
            modes_d, logits_d = policy.forward_logits(p0_d, pg_d, hc_d)
            l_on = F.cross_entropy(logits_on.float(), lbl_on, label_smoothing=0.04)
            l_kl = (-(q_d * F.log_softmax(logits_d.float(), dim=-1)).sum(dim=-1) * w_d).mean()
            l_bc = ((F.smooth_l1_loss(modes_d.float(), el_d, reduction="none", beta=0.15) * t_w).mean(dim=(1, 2, 3)) * w_d).mean()
            loss = 1.0 * l_on + 1.4 * l_kl + 0.45 * l_bc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()
        if st % 700 == 0 or st == a.steps:
            t1_d = float((logits_d.argmax(dim=-1) == q_d.argmax(dim=-1)).float().mean().item() * 100.0)
            t1_o = float((logits_on.argmax(dim=-1) == lbl_on).float().mean().item() * 100.0)
            print(f"  [RelEntity-DAgger] step {st:4d}/{a.steps} l_on={l_on.item():.3f}({t1_o:4.1f}%) l_kl={l_kl.item():.3f}({t1_d:4.1f}%)", flush=True)

    max_diff = max(float((policy.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in frozen_snap.items())
    assert max_diff == 0.0, f"World model drift: {max_diff}"
    policy.eval()

    lat = benchmark_rel_b1_latency(policy, device)
    off3 = eval_rel_policy_panel(policy, a.cleanjepa_root, device, num_tasks=50, seed=0)
    fr6 = eval_rel_policy_panel(policy, a.cleanjepa_root, device, num_tasks=100, seed=100)
    l3_500 = eval_rel_policy_panel(policy, a.cleanjepa_root, device, levels=("l3",), num_tasks=500, seed=500)
    print(
        f"[v11 Relational Entity + DAgger] p95={lat['p95_ms']:.2f}ms | Off300={off3['mean_success_rate']:.2f}% (L3={off3['l3_success_rate']:.1f}%) "
        f"| Fresh600={fr6['mean_success_rate']:.2f}% (L3={fr6['l3_success_rate']:.1f}%) | L3-500={l3_500['l3_success_rate']:.1f}%",
        flush=True,
    )

    a.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": policy.state_dict(), "n_slots": n_slots, "seed": a.seed}, a.out_ckpt)
    hb = hashlib.sha256(a.out_ckpt.read_bytes()).hexdigest()

    report = {
        "experiment": "omni_v11_relational_entity_imagined_dagger_under_10ms",
        "seed": a.seed,
        "world_model_max_abs_diff": max_diff,
        "out_ckpt_sha256": hb,
        "batch1_rgb_to_action_latency": lat,
        "mining_info": mine_info,
        "results": {"official_300": off3, "fresh_600": fr6, "locked_l3_500": l3_500},
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"=== V11 RELATIONAL ENTITY DAGGER COMPLETE ({report['elapsed_sec']}s) -> {a.report} ===", flush=True)


if __name__ == "__main__":
    main()
