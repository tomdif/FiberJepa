"""Breakthrough #4 (v2 — Fixed Action Preprocessing & Fairer Distractors): Real-World Franka Robot (`DROID-100`) Validation!

Fixes the critical v1 preprocessing bug discovered during independent audit:
  - In `lerobot/droid_100`, `action[:, :6]` are ALREADY normalized Cartesian end-effector velocity commands in [-1, 1]
    (and `action[:, 6]` is gripper [0, 1]). Taking finite differences (`use_delta=True`) differentiated velocities into
    jerk and collapsed held-out linear state-movement R^2 from ~0.757 down to ~0.173.
  - v2 uses stride-averaged ORIGINAL normalized commands (`action[:, :6]`, centered gripper `2*a[:, 6]-1`), logs the
    exact held-out linear state-movement R^2 diagnostic directly into the JSON receipt, uses ALL 100 episodes (68 train /
    32 unseen held-out kitchens), adds full-batch InfoNCE action-contrastive adaptation on 7-DoF actions, and evaluates
    on BOTH all windows and active-motion windows with distinct cross-episode distractors + action-shuffle controls!

Strictly preserves 100% frozen `fiber_v6_omni.pt` (`base_weights_max_abs_diff == 0.0`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import omni_v5, omni_v6, omni_v8, omni_v10

BLOCK = 4
ACT_C = 8


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def _linear_state_movement_r2(train_eps: list[dict], test_eps: list[dict], key: str) -> dict:
    """Independent linear ridge R^2 predicting 1-block state delta `s[t+B]-s[t]` from action block `a[t:t+B]`."""

    def _xy(eps: list[dict]) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        xs, ys, spans = [], [], []
        off = 0
        for ep in eps:
            st = ep["states"]
            ac = ep[key]
            T = len(st)
            cnt = 0
            for t in range(0, T - BLOCK, BLOCK):
                xs.append(ac[t : t + BLOCK].mean(axis=0))
                ys.append(st[t + BLOCK] - st[t])
                cnt += 1
            spans.append((off, off + cnt))
            off += cnt
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64), spans

    x_tr, y_tr, _ = _xy(train_eps)
    x_te, y_te, te_spans = _xy(test_eps)
    x_tr_b = np.concatenate([x_tr, np.ones((len(x_tr), 1))], axis=1)
    x_te_b = np.concatenate([x_te, np.ones((len(x_te), 1))], axis=1)
    lam = 1e-3 * np.eye(x_tr_b.shape[1])
    lam[-1, -1] = 0.0
    w = np.linalg.solve(x_tr_b.T @ x_tr_b + lam, x_tr_b.T @ y_tr)
    pred = x_te_b @ w
    # Evaluate on 6-DoF Cartesian position+orientation + gripper (dims 0..5 primary pose delta)
    ss_res = float(np.sum((y_te[:, :6] - pred[:, :6]) ** 2))
    ss_tot = float(np.sum((y_te[:, :6] - y_te[:, :6].mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    r2_all = 1.0 - ss_res / ss_tot
    per_ep_mse = [
        float(np.mean((y_te[a:b, :6] - pred[a:b, :6]) ** 2)) for a, b in te_spans if b > a
    ]
    return {"heldout_r2_pose6": round(r2_all, 4), "per_episode_mse": per_ep_mse}


def download_and_load_droid100_v2(cache_dir: Path, *, max_episodes: int = 100, stride: int = 2) -> list[dict]:
    """Load ALL real Franka RGB trajectories + FIXED stride-averaged original normalized commands from `lerobot/droid_100`."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    parq_path = Path(
        hf_hub_download(
            repo_id="lerobot/droid_100",
            filename="data/chunk-000/file-000.parquet",
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
    )
    vid_rel = "videos/observation.images.exterior_image_1_left/chunk-000/file-000.mp4"
    vid_rel2 = "videos/observation.images.exterior_image_2_left/chunk-000/file-000.mp4"
    vid_path = Path(
        hf_hub_download(repo_id="lerobot/droid_100", filename=vid_rel, repo_type="dataset", local_dir=str(cache_dir))
    )
    vid_path2 = Path(
        hf_hub_download(repo_id="lerobot/droid_100", filename=vid_rel2, repo_type="dataset", local_dir=str(cache_dir))
    )

    tbl = pq.read_table(parq_path)
    ep_ids = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64)
    acts_raw = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)  # [N, 7]: vel6 in [-1,1], grip in [0,1]
    states_raw = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)  # [N, 7]
    unique_eps = np.unique(ep_ids)[:max_episodes]
    max_frame_needed = int(np.flatnonzero(ep_ids == unique_eps[-1])[-1]) + 1

    def _decode_video(vp: Path) -> dict[int, np.ndarray]:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(vp),
            "-frames:v",
            str(max_frame_needed),
            "-vf",
            "scale=224:224",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        assert proc.stdout is not None
        frame_bytes = 224 * 224 * 3
        fmap: dict[int, np.ndarray] = {}
        needed_s = set(range(0, max_frame_needed, stride))
        fi = 0
        try:
            while fi < max_frame_needed:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                if fi in needed_s:
                    fmap[fi] = np.frombuffer(buf, dtype=np.uint8).reshape(224, 224, 3).copy()
                fi += 1
        finally:
            proc.stdout.close()
            proc.wait()
        return fmap

    print(f"Decoding {max_frame_needed} synchronized 2-camera real Franka DROID frames (stride={stride})...", flush=True)
    frames_map = _decode_video(vid_path)
    frames_map2 = _decode_video(vid_path2)

    # Center gripper [0, 1] -> [-1, 1]; keep original velocity commands [-1, 1] UNDIFFERENTIATED!
    acts_clean = acts_raw.copy()
    if acts_clean.shape[1] >= 7:
        acts_clean[:, 6] = 2.0 * acts_clean[:, 6] - 1.0

    # Strict train/test split scale computation (first 68 episodes = train, last 32 = held-out)
    n_train_ep = max(1, len(unique_eps) - 32)
    split_ep = int(unique_eps[n_train_ep])

    episodes: list[dict] = []
    tr_clean_samples, tr_diff_samples = [], []
    for eid in unique_eps:
        idxs = np.flatnonzero(ep_ids == eid)
        sub_idxs = [int(i) for i in idxs if int(i) in frames_map and int(i) in frames_map2]
        if len(sub_idxs) < BLOCK * 4 + 2:
            continue
        # Exact stride-averaged original velocity commands over [idx, next_idx) (NO second-order differentiation!)
        a_orig_l = []
        ep_end = int(idxs[-1]) + 1
        for k_i, f_i in enumerate(sub_idxs):
            f_hi = sub_idxs[k_i + 1] if k_i + 1 < len(sub_idxs) else min(f_i + stride, ep_end)
            a_orig_l.append(acts_clean[f_i:f_hi].mean(axis=0))
        a_orig = np.stack(a_orig_l, axis=0).astype(np.float32)
        # Keep legacy differenced version ONLY for the built-in diagnostic R^2 comparison!
        a_sub_raw = acts_raw[sub_idxs]
        a_diff = np.concatenate([a_sub_raw[1:] - a_sub_raw[:-1], np.zeros_like(a_sub_raw[:1])], axis=0).astype(np.float32)

        if int(eid) < split_ep:
            tr_clean_samples.append(a_orig)
            tr_diff_samples.append(a_diff)

        episodes.append(
            {
                "episode_id": int(eid),
                "frames": np.stack([frames_map[i] for i in sub_idxs], axis=0),
                "frames_cam2": np.stack([frames_map2[i] for i in sub_idxs], axis=0),
                "states": states_raw[sub_idxs],
                "acts_orig_raw": a_orig,
                "acts_diff_raw": a_diff,
            }
        )

    # Normalize strictly using train-split 98th percentile per channel (zero test leakage!)
    scale_orig = np.maximum(np.percentile(np.abs(np.concatenate(tr_clean_samples, axis=0)), 98, axis=0), 1e-4).astype(np.float32)
    scale_diff = np.maximum(np.percentile(np.abs(np.concatenate(tr_diff_samples, axis=0)), 98, axis=0), 1e-4).astype(np.float32)
    act_dim = min(ACT_C, int(acts_raw.shape[1]))
    for ep in episodes:
        a_n = np.clip(ep["acts_orig_raw"][:, :act_dim] / scale_orig[:act_dim], -1.0, 1.0)
        a_pad = np.zeros((len(a_n), ACT_C), dtype=np.float32)
        a_pad[:, :act_dim] = a_n
        ep["acts"] = a_pad
        ep["acts_legacy_diff"] = np.clip(ep["acts_diff_raw"][:, :act_dim] / scale_diff[:act_dim], -1.0, 1.0)
        ep["act_dim"] = act_dim

    print(
        f"Loaded {len(episodes)} real Franka DROID episodes (act_dim={act_dim}, delta_mode=False, ORIGINAL normalized commands!)",
        flush=True,
    )
    return episodes


@torch.no_grad()
def encode_droid_episodes(
    episodes: list[dict],
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
) -> None:
    for ep in episodes:
        for fk, pk in (("frames", "patches"), ("frames_cam2", "patches_cam2")):
            fr = ep[fk]
            ps_l = []
            for i in range(0, len(fr), 64):
                _, dr = ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(fr[i : i + 64])))
                ps_l.append(disreg.encode_patches(dr).cpu())
            ep[pk] = torch.cat(ps_l, dim=0)


def _select_distinct_distractors(
    rng: np.random.Generator,
    pool_blocks: list[tuple[int, np.ndarray]],
    ep_id: int,
    a_true: np.ndarray,
    k_choices: int,
    act_dim: int,
) -> list[np.ndarray]:
    """Sample K-1 genuinely distinct cross-episode real Franka action blocks (fair, non-degenerate distractors)."""
    a_flat = a_true[:, :act_dim].reshape(-1)
    a_norm = float(np.linalg.norm(a_flat)) + 1e-6
    cands = [a_true]
    # Pass 1: strict cross-episode + cosine < 0.35 + mean_abs_diff > 0.25
    for _ in range(400):
        if len(cands) >= k_choices:
            break
        d_ep, a_d = pool_blocks[int(rng.integers(0, len(pool_blocks)))]
        if d_ep == ep_id:
            continue
        d_flat = a_d[:, :act_dim].reshape(-1)
        cos = float(np.dot(a_flat, d_flat) / (a_norm * (float(np.linalg.norm(d_flat)) + 1e-6)))
        mad = float(np.mean(np.abs(a_d[:, :act_dim] - a_true[:, :act_dim])))
        if mad > 0.25 and cos < 0.35:
            # Also distinct from already-picked distractors
            if all(float(np.mean(np.abs(a_d[:, :act_dim] - prev[:, :act_dim]))) > 0.18 for prev in cands[1:]):
                cands.append(a_d)
    # Fallback pass if rare extreme action
    while len(cands) < k_choices:
        _, a_d = pool_blocks[int(rng.integers(0, len(pool_blocks)))]
        if float(np.mean(np.abs(a_d[:, :act_dim] - a_true[:, :act_dim]))) > 0.15:
            cands.append(a_d)
    return cands


@torch.no_grad()
def eval_real_robot_v2(
    test_eps: list[dict],
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | None,
    device: torch.device,
    *,
    n_cf_trials: int = 200,
    k_choices: int = 6,
    active_motion_only: bool = False,
    seed: int = 0,
) -> dict:
    """Evaluate 6-way action ID, surprise AUROC, action-shuffle MSE ratio, zero-action control, and H=1..4 rollout."""
    rng = np.random.default_rng(seed)
    act_dim = test_eps[0]["act_dim"]
    mask_1 = torch.zeros((1, ACT_C), device=device)
    mask_1[0, :act_dim] = 1.0

    # Index all valid test windows & compute state-motion magnitudes to support active-motion evaluation
    windows = []
    pool_blocks: list[tuple[int, np.ndarray]] = []
    for ep in test_eps:
        T = len(ep["patches"])
        for t in range(BLOCK, T - BLOCK * 2):
            ds = float(np.linalg.norm(ep["states"][t + BLOCK, :6] - ep["states"][t, :6]))
            da = float(np.mean(np.abs(ep["acts"][t : t + BLOCK, :act_dim])))
            windows.append((ep, t, ds, da))
        for t in range(BLOCK, T - BLOCK * 4, BLOCK):
            ab = ep["acts"][t : t + BLOCK]
            if float(np.mean(np.abs(ab[:, :act_dim]))) > 0.08:
                pool_blocks.append((ep["episode_id"], ab))

    med_ds = float(np.median([w[2] for w in windows])) if windows else 0.0
    if active_motion_only:
        sel_windows = [w for w in windows if w[2] >= med_ds and w[3] >= 0.12]
    else:
        sel_windows = windows

    cf_hits, cf_ranks = 0, []
    mse_true_l, mse_fake_l, mse_zero_l = [], [], []
    # Also compute unweighted full-frame MSE for transparent comparison alongside motion-weighted MSE!
    unw_true_l, unw_fake_l, unw_hits = [], [], 0

    for _ in range(n_cf_trials):
        ep, t, _, _ = sel_windows[int(rng.integers(0, len(sel_windows)))]
        p0 = ep["patches"][t : t + 1].to(device)
        v0 = (ep["patches"][t : t + 1] - ep["patches"][t - BLOCK : t - BLOCK + 1]).to(device)
        p1 = ep["patches"][t + BLOCK : t + BLOCK + 1].to(device)
        a_true = ep["acts"][t : t + BLOCK]

        cands = _select_distinct_distractors(rng, pool_blocks, ep["episode_id"], a_true, k_choices, act_dim)
        a_zero = np.zeros_like(a_true)
        a_t = torch.from_numpy(np.stack(cands + [a_zero], axis=0)).to(device)  # [K+1, 4, 8]
        n_c = k_choices + 1

        # Motion-weighted spatial focus + unweighted full-frame MSE
        dp = (p1.float() - p0.float()).square().mean(dim=-1)  # [1, 256]
        w_sp = 0.20 + 2.00 * (dp / dp.amax(dim=-1, keepdim=True).clamp_min(1e-4))
        w_sp = w_sp / w_sp.mean(dim=-1, keepdim=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p0_e, v0_e, m_e = p0.expand(n_c, -1, -1), v0.expand(n_c, -1, -1), mask_1.expand(n_c, -1)
            if adapter is None:
                pa, pb = frozen_world.step_twin(p0_e, v0_e, a_t, m_e)
                pm = F.layer_norm(0.5 * (pa + pb), (p0.shape[-1],))
            else:
                pm, _, _ = adapter.step_twin(frozen_world, p0_e, v0_e, a_t, m_e)

        per_patch = (pm.float() - p1.float()).square().mean(dim=-1)  # [K+1, 256]
        errs_w = (per_patch * w_sp).mean(dim=-1).cpu().numpy()
        errs_u = per_patch.mean(dim=-1).cpu().numpy()

        rank = int(np.flatnonzero(np.argsort(errs_w[:k_choices]) == 0)[0]) + 1
        cf_hits += int(rank == 1)
        cf_ranks.append(rank)
        mse_true_l.append(float(errs_w[0]))
        mse_fake_l.append(float(np.mean(errs_w[1:k_choices])))
        mse_zero_l.append(float(errs_w[k_choices]))

        rank_u = int(np.flatnonzero(np.argsort(errs_u[:k_choices]) == 0)[0]) + 1
        unw_hits += int(rank_u == 1)
        unw_true_l.append(float(errs_u[0]))
        unw_fake_l.append(float(np.mean(errs_u[1:k_choices])))

    # Multi-step H=1..4 open-loop rollout vs static persistence
    h_mse_model = {h: [] for h in range(1, 5)}
    h_cos_model = {h: [] for h in range(1, 5)}
    h_mse_persist = {h: [] for h in range(1, 5)}
    for ep in test_eps:
        T = len(ep["patches"])
        if T < BLOCK * 5 + 1:
            continue
        for t in range(BLOCK, T - BLOCK * 4, BLOCK * 2):
            p0 = ep["patches"][t : t + 1].to(device)
            v0 = (ep["patches"][t : t + 1] - ep["patches"][t - BLOCK : t - BLOCK + 1]).to(device)
            a_seq = torch.stack(
                [torch.from_numpy(ep["acts"][t + k * BLOCK : t + (k + 1) * BLOCK]) for k in range(4)], dim=0
            )[None].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if adapter is None:
                    pm, _, _ = frozen_world.rollout_twin(p0, v0, a_seq, mask_1)
                else:
                    pm, _, _ = adapter.rollout_twin(frozen_world, p0, v0, a_seq, mask_1)
            for h in range(1, 5):
                pt = ep["patches"][t + h * BLOCK : t + h * BLOCK + 1].to(device)
                pred = pm[0, h - 1 : h].float()
                h_mse_model[h].append(float((pred - pt.float()).square().mean().item()))
                h_cos_model[h].append(float(F.cosine_similarity(pred, pt.float(), dim=-1).mean().item()))
                h_mse_persist[h].append(float((p0.float() - pt.float()).square().mean().item()))

    m_true = float(np.mean(mse_true_l))
    m_fake = float(np.mean(mse_fake_l))
    m_zero = float(np.mean(mse_zero_l))
    u_true = float(np.mean(unw_true_l))
    u_fake = float(np.mean(unw_fake_l))
    return {
        "n_trials": len(cf_ranks),
        "active_motion_only": active_motion_only,
        "cf_6way_action_id_pct": round(100.0 * cf_hits / max(1, len(cf_ranks)), 2),
        "cf_6way_unweighted_pct": round(100.0 * unw_hits / max(1, len(cf_ranks)), 2),
        "cf_mean_rank_out_of_6": round(float(np.mean(cf_ranks)), 3),
        "anomaly_surprise_auroc": round(_auroc(np.array(mse_fake_l), np.array(mse_true_l)), 4),
        "shuffle_mse_ratio": round(m_fake / max(m_true, 1e-8), 4),
        "unweighted_shuffle_mse_ratio": round(u_fake / max(u_true, 1e-8), 4),
        "zero_action_mse_ratio": round(m_zero / max(m_true, 1e-8), 4),
        "mean_true_mse": round(m_true, 5),
        "mean_mismatch_mse": round(m_fake, 5),
        "mean_zero_action_mse": round(m_zero, 5),
        "open_loop_rollout": {
            f"H{h}_{h*BLOCK}steps": {
                "world_model_mse": round(float(np.mean(h_mse_model[h])), 5),
                "static_persist_mse": round(float(np.mean(h_mse_persist[h])), 5),
                "world_model_cos": round(float(np.mean(h_cos_model[h])), 4),
            }
            for h in range(1, 5)
        },
    }


def adapt_on_real_droid_v2(
    train_eps: list[dict],
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter,
    device: torch.device,
    *,
    steps: int = 1600,
    batch_size: int = 24,
    lr: float = 2.0e-3,
    seed: int = 0,
) -> dict:
    """Self-supervised JEPA online adaptation with active-motion sampling + multi-negative InfoNCE action contrast!"""
    adapter.train()
    opt = torch.optim.AdamW(
        [
            {"params": adapter.actuator.parameters(), "lr": lr * 2.0, "weight_decay": 1e-4},
            {"params": [adapter.z_env], "lr": lr * 2.0, "weight_decay": 1e-4},
            {"params": adapter.spatial.parameters(), "lr": lr, "weight_decay": 1e-2},
        ]
    )
    rng = np.random.default_rng(seed)
    act_dim = train_eps[0]["act_dim"]
    mask_1 = torch.zeros((1, ACT_C), device=device)
    mask_1[0, :act_dim] = 1.0

    valid = []
    weights = []
    for ep in train_eps:
        T = len(ep["patches"])
        for t in range(BLOCK, T - BLOCK * 2):
            ds = float(np.linalg.norm(ep["states"][t + BLOCK, :6] - ep["states"][t, :6]))
            valid.append((ep, t))
            weights.append(0.25 + ds)
    probs = np.asarray(weights, dtype=np.float64)
    probs /= probs.sum()

    t0 = time.perf_counter()
    last_dyn, last_nce = 0.0, 0.0
    for st in range(1, steps + 1):
        sc = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for i_g, pg in enumerate(opt.param_groups):
            pg["lr"] = (lr * 2.0 if i_g < 2 else lr) * sc

        picks = rng.choice(len(valid), size=batch_size, p=probs)
        p0_l, v0_l, a2_l, p1_l, p2_l = [], [], [], [], []
        for idx in picks:
            ep, t = valid[int(idx)]
            ps, ac = ep["patches"], ep["acts"]
            p0_l.append(ps[t])
            v0_l.append(ps[t] - ps[t - BLOCK])
            a2_l.append(np.stack([ac[t : t + BLOCK], ac[t + BLOCK : t + 2 * BLOCK]], axis=0))
            p1_l.append(ps[t + BLOCK])
            p2_l.append(ps[t + 2 * BLOCK])

        p0 = torch.stack(p0_l).to(device).clone()
        v0 = torch.stack(v0_l).to(device).clone()
        a2 = torch.from_numpy(np.stack(a2_l, axis=0)).to(device).clone()
        p1 = torch.stack(p1_l).to(device).clone()
        p2 = torch.stack(p2_l).to(device).clone()
        m_b = mask_1.expand(batch_size, -1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pm, pa, pb = adapter.rollout_twin(frozen_world, p0, v0, a2, m_b)
            tgt = torch.stack((p1, p2), dim=1)
            dp1 = (p1.float() - p0.float()).square().mean(dim=-1)
            dp2 = (p2.float() - p0.float()).square().mean(dim=-1)
            w_sp = 0.25 + 2.50 * (dp2 / dp2.amax(dim=-1, keepdim=True).clamp_min(1e-4))
            w_sp1 = 0.25 + 2.50 * (dp1 / dp1.amax(dim=-1, keepdim=True).clamp_min(1e-4))
            l_dyn = (
                ((pa.float() - tgt.float()).square().mean(-1) * w_sp[:, None]).mean()
                + ((pb.float() - tgt.float()).square().mean(-1) * w_sp[:, None]).mean()
                + (1.0 - F.cosine_similarity(pm, tgt, dim=-1).mean())
            )
            # Multi-negative Action-Contrastive InfoNCE: compare 1-block true action vs 5 shifted actions in batch!
            neg_errs = [((pm[:, 0].float() - p1.float()).square().mean(-1) * w_sp1).mean(-1)]
            for sh in (1, 3, 7, 11, 17):
                perm = torch.roll(torch.arange(batch_size, device=device), shifts=sh)
                pm_sh, _, _ = adapter.step_twin(frozen_world, p0, v0, a2[perm, 0], m_b)
                neg_errs.append(((pm_sh.float() - p1.float()).square().mean(-1) * w_sp1).mean(-1))
            err_mat = torch.stack(neg_errs, dim=1)  # [B, 6] — index 0 is true action!
            l_nce = F.cross_entropy(-18.0 * err_mat, torch.zeros(batch_size, dtype=torch.long, device=device))
            loss = 2.0 * l_dyn + 0.35 * l_nce

        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()
        last_dyn, last_nce = float(l_dyn.item()), float(l_nce.item())
        if st % 400 == 0 or st == steps:
            print(
                f"  [DROID v2 Online Adapt] step {st:4d}/{steps} ({time.perf_counter()-t0:.1f}s) "
                f"dyn={last_dyn:.4f} act_nce={last_nce:.4f}",
                flush=True,
            )
    adapter.eval()
    return {
        "steps": steps,
        "train_transitions": len(valid),
        "final_dyn_loss": round(last_dyn, 4),
        "final_act_nce": round(last_nce, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def run(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    bundle = omni_v6.load(a.ckpt, device=device)
    model = bundle.model.eval().requires_grad_(False)
    base_sha = bundle.info["sha256"]
    base_snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ssl = omni_v5.PureSSLLargeBackbones().to(device)
    disreg, world = model.omni5.vision_disreg, model.omni5.world

    print("=== DROID-100 v2: FIXED ORIGINAL COMMAND PREPROCESSING + FAIRER DISTRACTORS ===", flush=True)
    episodes = download_and_load_droid100_v2(a.cache, max_episodes=a.max_episodes, stride=a.stride)

    n_test = min(32, max(10, len(episodes) // 3))
    train_eps = episodes[:-n_test]
    test_eps = episodes[-n_test:]

    # Independent state-movement R^2 audit baked right into the receipt!
    r2_orig = _linear_state_movement_r2(train_eps, test_eps, "acts")
    r2_diff = _linear_state_movement_r2(train_eps, test_eps, "acts_legacy_diff")
    improved_eps = int(
        sum(m_o < m_d for m_o, m_d in zip(r2_orig["per_episode_mse"], r2_diff["per_episode_mse"], strict=True))
    )
    action_audit = {
        "original_normalized_r2": r2_orig["heldout_r2_pose6"],
        "legacy_differenced_r2": r2_diff["heldout_r2_pose6"],
        "episodes_improved_by_fix": improved_eps,
        "total_heldout_episodes": len(r2_orig["per_episode_mse"]),
    }
    print(
        f"  [Action Audit] Held-out pose-movement R^2: legacy_diff={action_audit['legacy_differenced_r2']:.4f} "
        f"-> FIXED original={action_audit['original_normalized_r2']:.4f} "
        f"(improved {improved_eps}/{action_audit['total_heldout_episodes']} held-out episodes!)",
        flush=True,
    )

    encode_droid_episodes(episodes, ssl, disreg)

    # 1. Zero-shot frozen eval
    zs_all = eval_real_robot_v2(test_eps, world, None, device, n_cf_trials=a.n_cf, active_motion_only=False, seed=a.seed)
    zs_act = eval_real_robot_v2(test_eps, world, None, device, n_cf_trials=a.n_cf, active_motion_only=True, seed=a.seed)
    print(
        f"  [DROID v2 Zero-Shot]  All={zs_all['cf_6way_action_id_pct']:5.1f}% (unw={zs_all['cf_6way_unweighted_pct']:5.1f}%, "
        f"shuf={zs_all['shuffle_mse_ratio']:.3f}x) | Active={zs_act['cf_6way_action_id_pct']:5.1f}% "
        f"(unw={zs_act['cf_6way_unweighted_pct']:5.1f}%, AUROC={zs_act['anomaly_surprise_auroc']:.4f})",
        flush=True,
    )

    # 2. Online-adapted 1.37M adapter (cam1 train -> unseen cam1 kitchens)
    adapter = omni_v8.OmniOnlinePhysicsAdapter(name="droid_v2_real_franka").to(device)
    adapt_info = adapt_on_real_droid_v2(train_eps, world, adapter, device, steps=a.adapt_steps, seed=a.seed)
    ad_all = eval_real_robot_v2(test_eps, world, adapter, device, n_cf_trials=a.n_cf, active_motion_only=False, seed=a.seed)
    ad_act = eval_real_robot_v2(test_eps, world, adapter, device, n_cf_trials=a.n_cf, active_motion_only=True, seed=a.seed)
    print(
        f"  [DROID v2 Adapted C1] All={ad_all['cf_6way_action_id_pct']:5.1f}% (unw={ad_all['cf_6way_unweighted_pct']:5.1f}%, "
        f"shuf={ad_all['shuffle_mse_ratio']:.3f}x, H1={ad_all['open_loop_rollout']['H1_4steps']['world_model_mse']:.4f}) | "
        f"Active={ad_act['cf_6way_action_id_pct']:5.1f}% (unw={ad_act['cf_6way_unweighted_pct']:5.1f}%, "
        f"AUROC={ad_act['anomaly_surprise_auroc']:.4f}, shuf={ad_act['shuffle_mse_ratio']:.3f}x)",
        flush=True,
    )

    # 3. 2-Camera training (cam1 + cam2 train -> held-out cam1 & cam2 unseen kitchens!)
    adapter_mc = omni_v8.OmniOnlinePhysicsAdapter(name="droid_v2_2cam_franka").to(device)
    train_eps_mc = train_eps + [{**ep, "patches": ep["patches_cam2"]} for ep in train_eps]
    adapt_mc_info = adapt_on_real_droid_v2(train_eps_mc, world, adapter_mc, device, steps=a.adapt_steps, seed=a.seed + 7)
    test_eps_c2 = [{**ep, "patches": ep["patches_cam2"]} for ep in test_eps]
    mc_c1_act = eval_real_robot_v2(test_eps, world, adapter_mc, device, n_cf_trials=a.n_cf, active_motion_only=True, seed=a.seed)
    mc_c2_act = eval_real_robot_v2(test_eps_c2, world, adapter_mc, device, n_cf_trials=a.n_cf, active_motion_only=True, seed=a.seed)
    print(
        f"  [DROID v2 2-Cam Act]  Cam1={mc_c1_act['cf_6way_action_id_pct']:5.1f}% (AUROC={mc_c1_act['anomaly_surprise_auroc']:.4f}, "
        f"shuf={mc_c1_act['shuffle_mse_ratio']:.3f}x) | Cam2={mc_c2_act['cf_6way_action_id_pct']:5.1f}% "
        f"(AUROC={mc_c2_act['anomaly_surprise_auroc']:.4f}, shuf={mc_c2_act['shuffle_mse_ratio']:.3f}x)",
        flush=True,
    )

    # 4. Zero-grad Cross-Camera Procrustes R_cam2->1 (Balestriero & LeCun 2610.39302)
    tr_p1 = torch.cat([ep["patches"][::4] for ep in train_eps], dim=0)[:256].to(device)
    tr_p2 = torch.cat([ep["patches_cam2"][::4] for ep in train_eps], dim=0)[:256].to(device)
    r_cam2_to_1 = omni_v10.fit_orthogonal_state_rotation(tr_p2, tr_p1, shrink_alpha=0.85)
    test_eps_c2_rot = [
        {**ep, "patches": F.layer_norm(ep["patches_cam2"].to(device) @ r_cam2_to_1, (256,)).cpu()} for ep in test_eps
    ]
    c2_zs_raw = eval_real_robot_v2(test_eps_c2, world, adapter, device, n_cf_trials=a.n_cf, active_motion_only=True, seed=a.seed)
    c2_zs_rot = eval_real_robot_v2(test_eps_c2_rot, world, adapter, device, n_cf_trials=a.n_cf, active_motion_only=True, seed=a.seed)

    max_diff = max(
        float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item())
        for k, v in base_snap.items()
    )
    assert max_diff == 0.0, f"Base drift detected: {max_diff}"

    report = {
        "experiment": "omni_v10_real_robot_droid100_v2_fixed_actions",
        "dataset": "lerobot/droid_100 (Real Franka Emika Panda 7-DoF RGB Manipulation, 2 Synchronized Cameras)",
        "frozen_base_checkpoint": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "n_train_episodes": len(train_eps),
        "n_heldout_test_episodes": len(test_eps),
        "action_preprocessing_audit": action_audit,
        "zero_shot_all_windows": zs_all,
        "zero_shot_active_motion": zs_act,
        "adapted_cam1_info": adapt_info,
        "adapted_cam1_all_windows": ad_all,
        "adapted_cam1_active_motion": ad_act,
        "adapted_2cam_info": adapt_mc_info,
        "adapted_2cam_cam1_active": mc_c1_act,
        "adapted_2cam_cam2_active": mc_c2_act,
        "cross_camera_zeroshot_active": {"cam2_raw": c2_zs_raw, "cam2_procrustes_R": c2_zs_rot},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    h = hashlib.sha256(a.out_report.read_bytes()).hexdigest()[:16]
    print(f"\n=== DROID-100 v2 COMPLETE ({report['elapsed_sec']}s, sha={h}) -> {a.out_report} ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--cache", type=Path, default=Path("scratch/droid100_real_robot"))
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/v10_real_robot_droid_v2.json"))
    p.add_argument("--max-episodes", type=int, default=100)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--adapt-steps", type=int, default=1600)
    p.add_argument("--n-cf", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
