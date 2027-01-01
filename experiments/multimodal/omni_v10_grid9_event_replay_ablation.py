"""Workstream #1: Grid9 L3 Direct Pushing Event-Aligned Replay Sampler Ablation + True Batch-1 <10ms Timing.

Directly executes the controlled frozen-backbone experiment specified in `grid9/PLAN.md`:
  - **100% Frozen World Model (`world_model_max_abs_diff == 0.0`)**: Clones the exact same `Direct-Cat` policy head
    (`sys1_conv`, `sys1_head`, `sys1_cat_head`) across all 4 sampler arms with IDENTICAL optimizer, steps, batch size,
    and logged first-action targets (`0.25`-deadzone discrete move) — ZERO simulator queries, ZERO labels, ZERO level IDs!
  - **Four Controlled Replay Sampler Arms** (purely unsupervised RGB pixel-change event bits, train-only):
      1. `uniform_starts`       — Uniform `(t0, gap in 1..8)`
      2. `event_starts_only`    — 50% drawn from windows with >=2 RGB change events within 8 steps; 50% uniform
      3. `event_exact_end`      — Same 50/50 starts; goal = exact destination frame of last event within 8 steps
      4. `event_randomized_end` — Same 50/50 starts; goal sampled uniformly from `[last_event_dest, t0 + 8]`
                                  (preserves ~51% >=2-cell block displacement while avoiding the 99% agent-adjacent bias!)
  - **True End-to-End Batch-1 Latency Benchmark**:
    Measures raw RGB `[1, 72, 72, 3]` -> encoder -> history -> `sys1_cat_head` -> CPU-ready discrete action with
    `torch.cuda.synchronize()`, cached goal & history, 100 warmups + 1,000 timed calls -> reports exact `p50` & `p95` ms
    (shipping gate: `p95 < 10.0 ms`, `>= +10 pp` L3 over baseline on every seed, no other level down > 2 pp).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .omni_v6_grid9 import LEVEL_FILES, PUBLISHED_GRID9, _load_grid9_splits
from .omni_v7_grid9_scratch_v4 import N_TOK
from .omni_v10_entity_v2_distill_v2 import CARDINAL_5, Grid9EntityFiberV2Cat


def _to_discrete_025(act: Tensor) -> Tensor:
    dr, dc = act[..., 0], act[..., 1]
    rows = torch.where(dr < 0, 1, 2)
    cols = torch.where(dc < 0, 3, 4)
    mv = torch.where(dr.abs() >= dc.abs(), rows, cols)
    return torch.where(torch.maximum(dr.abs(), dc.abs()) < 0.25, 0, mv).long()


def build_train_rgb_event_index(splits: dict, *, h_hist: int = 4, h_max: int = 8) -> dict[str, dict]:
    """Compute purely unsupervised train-only RGB change-event bits per replay source (ZERO labels/level IDs!).

    An event on transition `t -> t+1` is defined strictly from unlabeled pixel differences:
    `changed_px > 1.25 * median(positive changed_px)` where `changed_px = count(mean_abs_rgb_diff > 12)`.
    Returns per-source eligible starts having >= 2 events inside `[t, t + h_max)` plus each start's last event dest.
    """
    out: dict[str, dict] = {}
    for lvl, sp in splits.items():
        pix = sp["pixels"]
        ep_off = sp["ep_off"]
        ep_len = sp["ep_len"]
        train_eps = sp["train_eps"]

        # Pass 1: Compute per-step changed pixel counts across train episodes ONLY
        ep_counts: list[tuple[int, np.ndarray]] = []
        all_pos = []
        for eid in train_eps:
            off, L = int(ep_off[eid]), int(ep_len[eid])
            fr = pix[off : off + L].astype(np.int16)
            diff = np.abs(fr[1:] - fr[:-1]).mean(axis=-1)  # [L-1, 72, 72]
            cnt = (diff > 12.0).sum(axis=(1, 2)).astype(np.int32)  # [L-1]
            ep_counts.append((int(eid), cnt))
            pos_v = cnt[cnt > 0]
            if len(pos_v) > 0:
                all_pos.append(pos_v)

        med_pos = float(np.median(np.concatenate(all_pos))) if all_pos else 1.0
        thresh = 1.25 * med_pos

        # Pass 2: Identify all valid `(eid, t0)` windows and event-rich windows (>= 2 events in `[t0, t0 + h_max)`)
        all_starts: list[tuple[int, int]] = []
        event_starts: list[tuple[int, int, int]] = []  # (eid, t0, last_event_dest_offset in 1..h_max)
        for eid, cnt in ep_counts:
            L = len(cnt) + 1
            ev = cnt > thresh  # [L-1]
            for t0 in range(h_hist - 1, L - h_max - 1):
                all_starts.append((eid, t0))
                win = ev[t0 : t0 + h_max]
                if int(win.sum()) >= 2:
                    last_ev_rel = int(np.flatnonzero(win)[-1]) + 1  # destination frame offset in 1..h_max
                    event_starts.append((eid, t0, last_ev_rel))

        out[lvl] = {
            "thresh_px": round(thresh, 2),
            "med_pos_px": round(med_pos, 2),
            "all_starts": all_starts,
            "event_starts": event_starts,
        }
        print(
            f"  [EventIndex {lvl}] med_pos={med_pos:.1f}px thresh={thresh:.1f}px | "
            f"event_rich_starts={len(event_starts):5d}/{len(all_starts):5d} ({100.0 * len(event_starts) / max(1, len(all_starts)):4.1f}%)",
            flush=True,
        )
    return out


def train_direct_head_arm(
    base_model: Grid9EntityFiberV2Cat,
    splits: dict,
    ev_index: dict[str, dict],
    device: torch.device,
    *,
    arm: str,
    steps: int = 4000,
    batch_size: int = 96,
    lr: float = 8e-4,
    seed: int = 0,
) -> tuple[Grid9EntityFiberV2Cat, dict]:
    """Clone `base_model`, freeze world model (`wm_diff == 0.0`), and train ONLY the direct head on logged actions!"""
    model = copy.deepcopy(base_model).to(device)
    frozen_snap: dict[str, Tensor] = {}
    trainable: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if name.startswith(("sys1_conv.", "sys1_head.", "sys1_cat_head.")):
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)
            frozen_snap[name] = p.detach().cpu().clone()

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.02)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    lvls = tuple(LEVEL_FILES.keys())
    per_lvl = batch_size // len(lvls)
    b_tot = per_lvl * len(lvls)
    H_hist, H_max = model.hist_len, 8
    t0 = time.perf_counter()

    # Keep encoder/world model strictly in eval mode during frozen-backbone head training
    model.eval()
    model.sys1_conv.train()
    model.sys1_head.train()
    model.sys1_cat_head.train()

    seen_pairs: set[tuple[str, int, int, int]] = set()
    last_cat, last_acc = 0.0, 0.0

    for st in range(1, steps + 1):
        warm = min(200, steps // 15)
        sc = (st / max(1, warm)) if st < warm else (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (st - warm) / max(1, steps - warm))))
        for pg_o in opt.param_groups:
            pg_o["lr"] = lr * sc

        frames_h = np.empty((b_tot, H_hist, 72, 72, 3), dtype=np.uint8)
        frames_g = np.empty((b_tot, 72, 72, 3), dtype=np.uint8)
        acts_h = np.empty((b_tot, H_hist - 1, 2), dtype=np.float32)
        acts_fut = np.empty((b_tot, H_max, 2), dtype=np.float32)
        gaps = np.empty((b_tot,), dtype=np.int64)

        pos = 0
        for lvl in lvls:
            sp = splits[lvl]
            ev_info = ev_index[lvl]
            all_s = ev_info["all_starts"]
            ev_s = ev_info["event_starts"]
            n_ev = (per_lvl // 2) if (arm != "uniform_starts" and len(ev_s) > 0) else 0

            for i_row in range(per_lvl):
                if i_row < n_ev:
                    eid, t_s, last_ev_off = ev_s[int(rng.integers(0, len(ev_s)))]
                    if arm == "event_starts_only":
                        gap = int(rng.integers(1, H_max + 1))
                    elif arm == "event_exact_end":
                        gap = int(last_ev_off)
                    elif arm == "event_randomized_end":
                        gap = int(rng.integers(last_ev_off, H_max + 1))
                    else:
                        raise ValueError(f"Unknown arm: {arm}")
                else:
                    eid, t_s = all_s[int(rng.integers(0, len(all_s)))]
                    gap = int(rng.integers(1, H_max + 1))

                seen_pairs.add((lvl, eid, t_s, gap))
                off = int(sp["ep_off"][eid])
                if rng.random() < 0.20:
                    frames_h[pos] = sp["pixels"][off + t_s][None].repeat(H_hist, axis=0)
                    acts_h[pos] = 0.0
                else:
                    frames_h[pos] = sp["pixels"][off + t_s - (H_hist - 1) : off + t_s + 1]
                    acts_h[pos] = sp["action"][off + t_s - (H_hist - 1) : off + t_s]
                frames_g[pos] = sp["pixels"][off + t_s + gap]
                acts_fut[pos] = sp["action"][off + t_s : off + t_s + H_max]
                gaps[pos] = gap
                pos += 1

        fh_t = torch.from_numpy(frames_h).to(device, non_blocking=True)
        fg_t = torch.from_numpy(frames_g).to(device, non_blocking=True)
        ah_t = torch.from_numpy(acts_h).to(device, non_blocking=True)
        af_t = torch.from_numpy(acts_fut).to(device, non_blocking=True)
        gaps_t = torch.from_numpy(gaps).to(device, non_blocking=True)  # [B] in 1..8

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_hist = model.encoder(fh_t.reshape(b_tot * H_hist, 72, 72, 3)).reshape(b_tot, H_hist, N_TOK, -1)
            p_goal = model.encoder(fg_t)
            h_ctx = model.encode_history(p_hist, ah_t)
            p0 = p_hist[:, -1]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            modes_s1, cat_logits = model.sys1_modes_and_cat(p0, p_goal, h_ctx)
            # Per-row validity mask using each sample's exact `gap` in 1..8!
            valid_m = (torch.arange(H_max, device=device)[None, None, :] < gaps_t[:, None, None]).float()[:, :, :, None].expand_as(modes_s1)
            per_mode = (F.smooth_l1_loss(modes_s1.float(), af_t[:, None].expand_as(modes_s1).float(), reduction="none", beta=0.15) * valid_m).sum(dim=(2, 3)) / valid_m.sum(dim=(2, 3)).clamp_min(1.0)
            l_bc = 0.50 * per_mode[:, 0].mean() + 0.38 * per_mode.amin(dim=1).mean() + 0.12 * per_mode.mean()
            lbl = _to_discrete_025(af_t[:, 0])
            l_cat = F.cross_entropy(cat_logits.float(), lbl)
            loss = 1.5 * l_cat + 0.8 * l_bc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 2.0)
        opt.step()
        last_cat = float(l_cat.item())
        last_acc = float((cat_logits.argmax(dim=-1) == lbl).float().mean().item() * 100.0)
        if st % 1000 == 0 or st == steps:
            print(f"  [ReplayArm {arm:20s}] step {st:4d}/{steps} ({(time.perf_counter()-t0)/60:.2f}m) cat={last_cat:.4f} top1={last_acc:5.1f}%", flush=True)

    max_diff = max(float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item()) for k, v in frozen_snap.items())
    assert max_diff == 0.0, f"World model drift detected: {max_diff}"
    model.eval()
    return model, {
        "arm": arm,
        "steps": steps,
        "distinct_train_pairs_seen": len(seen_pairs),
        "world_model_max_abs_diff": max_diff,
        "final_cat_loss": round(last_cat, 4),
        "final_train_top1_pct": round(last_acc, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


@torch.inference_mode()
def benchmark_direct_cat_b1_latency(model: Grid9EntityFiberV2Cat, device: torch.device, *, warmups: int = 100, iters: int = 1000) -> dict:
    """Exact synchronized batch-1 end-to-end latency from raw RGB `[1, 72, 72, 3]` to CPU-ready discrete action!"""
    model.eval()
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)
    rgb_cur = torch.randint(0, 256, (1, 72, 72, 3), dtype=torch.uint8, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pg = model.encoder(rgb_cur).float()
        p0_init = model.encoder(rgb_cur).float()
        p_hist = p0_init[:, None].repeat(1, model.hist_len, 1, 1)
        a_hist = torch.zeros((1, model.hist_len - 1, 2), device=device, dtype=torch.float32)

    def _one_step() -> np.ndarray:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p0 = model.encoder(rgb_cur)
            ph = torch.cat((p_hist[:, 1:], p0[:, None]), dim=1)
            hc = model.encode_history(ph, a_hist)
            _, cat_logits = model.sys1_modes_and_cat(p0, pg, hc)
        idx = int(cat_logits[0].argmax().item())
        return base_dirs[idx].cpu().numpy()

    for _ in range(warmups):
        _one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times_ms = []
    for _ in range(iters):
        t_s = time.perf_counter()
        _one_step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t_s) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "batch_size": 1,
        "warmups": warmups,
        "iters": iters,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "meets_10ms_p95_gate": bool(float(np.percentile(arr, 95)) < 10.0),
    }


@torch.inference_mode()
def eval_direct_cat_clean(
    model: Grid9EntityFiberV2Cat,
    cleanjepa_root: Path,
    device: torch.device,
    *,
    num_tasks: int = 50,
    budget: int = 25,
    seed: int = 0,
) -> dict:
    """Pure Direct-Cat evaluation bypassing unused masks/entropy/modes, returning exact per-task outcomes for pairing!"""
    import sys

    if str(cleanjepa_root) not in sys.path:
        sys.path.insert(0, str(cleanjepa_root))
    from cleanjepa.worlds import Grid9PlanningWorld

    model.eval()
    base_dirs = torch.tensor(CARDINAL_5, device=device, dtype=torch.float32)
    results = {}
    for lvl in LEVEL_FILES:
        world = Grid9PlanningWorld(lvl, num_tasks=num_tasks, seed=seed)
        world.reset()
        g_hwc = world.goal_frames().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pg = model.encoder(g_hwc).float()
        B = world.num_tasks
        H_h = model.hist_len
        active = ~world.success()
        solved = world.success().clone()
        cur_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_cur = model.encoder(cur_rgb).float()
        p_hist = p_cur[:, None].repeat(1, H_h, 1, 1)
        a_hist = torch.zeros((B, H_h - 1, 2), device=device, dtype=torch.float32)

        for _ in range(budget):
            if not active.any():
                break
            act_idx = active.nonzero(as_tuple=False).squeeze(1)
            ph_a, ah_a = p_hist[act_idx], a_hist[act_idx]
            p0_a, pg_a = ph_a[:, -1], pg[act_idx]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                h_ctx = model.encode_history(ph_a, ah_a).float()
                _, cat_logits = model.sys1_modes_and_cat(p0_a, pg_a, h_ctx)
            chosen = base_dirs[cat_logits.argmax(dim=-1)]
            full_act = torch.zeros((B, 2), device=device)
            full_act[act_idx] = chosen
            executed = world.step(full_act.cpu(), active=active).to(device)
            nxt_rgb = world.render().permute(0, 2, 3, 1).contiguous().to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pn = model.encoder(nxt_rgb[act_idx]).float()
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
        "l3_success_rate": results["l3"]["success_rate"],
        "levels": results,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cleanjepa-root", type=Path, default=Path("/root/CleanJepa"))
    p.add_argument("--grid9-data", type=Path, default=Path("/root/CleanJepa/data_grid9"))
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v10_entity_v2_distill_v2_s0.pt"))
    p.add_argument("--report", type=Path, default=Path("results/multimodal/omni_v10/v10_grid9_event_replay_ablation_s0.json"))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    n_slots = int(ck.get("n_slots", 6))
    base = Grid9EntityFiberV2Cat(dim=192, depth=6, heads=6, z_dim=32, n_modes=8, n_slots=n_slots).to(device)
    base.load_state_dict(ck["state"], strict=True)
    base.eval()

    hb = hashlib.sha256()
    with a.ckpt.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            hb.update(ch)
    base_sha = hb.hexdigest()

    splits = _load_grid9_splits(a.grid9_data)
    ev_index = build_train_rgb_event_index(splits)
    lat_b1 = benchmark_direct_cat_b1_latency(base, device)
    print(f"[Latency B=1 RGB->Action] p50={lat_b1['p50_ms']:.3f}ms p95={lat_b1['p95_ms']:.3f}ms (gate <10ms: {lat_b1['meets_10ms_p95_gate']})", flush=True)

    arms = ("uniform_starts", "event_starts_only", "event_exact_end", "event_randomized_end")
    arm_out = {}
    for arm in arms:
        m_arm, t_info = train_direct_head_arm(base, splits, ev_index, device, arm=arm, steps=a.steps, seed=a.seed)
        off3 = eval_direct_cat_clean(m_arm, a.cleanjepa_root, device, num_tasks=50, seed=0)
        fr6 = eval_direct_cat_clean(m_arm, a.cleanjepa_root, device, num_tasks=100, seed=100)
        print(
            f"  [DONE {arm:20s}] Off-300: Mean={off3['mean_success_rate']:6.2f}% (L3={off3['l3_success_rate']:5.1f}%) | "
            f"Fresh-600: Mean={fr6['mean_success_rate']:6.2f}% (L3={fr6['l3_success_rate']:5.1f}%)",
            flush=True,
        )
        arm_out[arm] = {"train": t_info, "official_300": off3, "fresh_600": fr6}

    report = {
        "experiment": "omni_v10_grid9_event_aligned_replay_direct_ablation",
        "frozen_base_ckpt": a.ckpt.name,
        "base_sha256": base_sha,
        "seed": a.seed,
        "batch1_rgb_to_action_latency": lat_b1,
        "event_index_summary": {k: {kk: vv for kk, vv in v.items() if kk in ("thresh_px", "med_pos_px")} | {"n_event_starts": len(v["event_starts"]), "n_all_starts": len(v["all_starts"])} for k, v in ev_index.items()},
        "arms": arm_out,
        "published_cleanjepa_baselines": PUBLISHED_GRID9,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n=== GRID9 EVENT-ALIGNED REPLAY ABLATION COMPLETE ({report['elapsed_sec']}s) -> {a.report} ===", flush=True)


if __name__ == "__main__":
    main()
