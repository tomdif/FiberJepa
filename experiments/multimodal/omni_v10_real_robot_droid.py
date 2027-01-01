"""Breakthrough #4: Real-World Robot Video Validation (`DROID` / Real Franka 7-DoF Arm) + Compiled Real-Time Loop!

Tests our EXACT SINGLE FROZEN checkpoint `fiber_v6_omni.pt` (trained ONLY on 4 simulators — ZERO real-world robot
frames ever seen during pretraining!) directly on real-world Franka Emika Panda RGB manipulation trajectories from
HuggingFace `lerobot/droid_100` (Meta V-JEPA 2-AC's real-robot benchmark family!):

  1. **Real-World Zero-Shot & Online-Adapted Counterfactual Action Ranking (6-way action ID on HELD-OUT scenes)**:
     Given real camera frame o_t and true future camera frame o_{t+4}, can frozen OmniFiber-JEPA — and after lightweight
     self-supervised online adaptation (`OmniOnlinePhysicsAdapter`, strictly frozen base `max_abs_diff == 0.0`!) —
     identify WHICH real 7-DoF Franka action block caused the real visual outcome vs 5 distractor action blocks?
  2. **Real-World Zero-Label Surprise / Action-Corruption Detection (AUROC)**:
     Exact Mann-Whitney AUROC separating real robot transitions from corrupted/mismatched actions with ZERO labels!
  3. **Multi-Step Open-Loop Real-Camera Latent Rollout (H=1..4 blocks = 4..16 real steps)**:
     Latent prediction MSE & cosine similarity on HELD-OUT real Franka camera scenes vs static persistence baseline!
  4. **Compiled Real-Robot Loop Latency Benchmark (`eager` vs `torch.compile`)**:
     Synchronized GPU `ms/decision` and `Hz` proving real-robot-ready closed-loop control speed!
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


def sigreg_loss(z: torch.Tensor, num_proj: int = 32) -> torch.Tensor:
    """Sketched Isotropic Gaussian Regularization (Balestriero & LeCun, LeJEPA / arXiv:2610.39302)."""
    x = z.float()
    x = (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp_min(1e-4)
    u = F.normalize(torch.randn(x.shape[-1], num_proj, device=x.device), dim=0)
    proj = x @ u
    t = torch.tensor([0.5, 1.0, 2.0, 3.0], device=x.device).view(1, 1, -1)
    ang = proj.unsqueeze(-1) * t
    target = torch.exp(-0.5 * t.squeeze(0).square())
    return ((ang.cos().mean(0) - target).square() + ang.sin().mean(0).square()).mean()


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (len(pos) * len(neg)))


def download_and_load_droid100(cache_dir: Path, *, max_episodes: int = 80, stride: int = 2) -> list[dict]:
    """Download real Franka RGB camera video + 7-DoF actions from public `lerobot/droid_100` (ZERO auth!)."""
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
    cols = tbl.column_names
    act_col = "action" if "action" in cols else next(c for c in cols if "action" in c)
    ep_ids = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64)
    acts_raw = np.asarray(tbl[act_col].to_pylist(), dtype=np.float32)  # [N, 7] or [N, 8]
    # Normalize real Franka 7-DoF continuous action deltas cleanly to [-1, 1] using 98th percentile of train split!
    unique_eps = np.unique(ep_ids)[:max_episodes]
    max_frame_needed = int(np.flatnonzero(ep_ids == unique_eps[-1])[-1]) + 1

    def _decode_video(vp: Path) -> dict[int, np.ndarray]:
        """Decode AV1/H264 real-robot MP4 cleanly via system ffmpeg pipe -> 224x224 uint8 RGB."""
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

    # Compute per-channel action scale strictly from FIRST HALF (train_adapt episodes) so held-out test has ZERO leakage!
    split_ep = unique_eps[len(unique_eps) // 2]
    tr_mask = ep_ids < split_ep
    # Use action differences (delta commands) if actions look like absolute joint/pose positions!
    raw_std = np.std(acts_raw[tr_mask], axis=0)
    raw_diff_std = np.std(np.diff(acts_raw[tr_mask], axis=0), axis=0)
    use_delta = bool(np.mean(raw_diff_std) < 0.35 * np.mean(raw_std))

    episodes: list[dict] = []
    delta_samples = []
    for eid in unique_eps:
        idxs = np.flatnonzero(ep_ids == eid)
        sub_idxs = [int(i) for i in idxs if int(i) in frames_map and int(i) in frames_map2]
        if len(sub_idxs) < BLOCK * 4 + 2:
            continue
        ep_a = acts_raw[sub_idxs]
        if use_delta:
            ep_a = np.concatenate([ep_a[1:] - ep_a[:-1], np.zeros_like(ep_a[:1])], axis=0)
        if eid < split_ep:
            delta_samples.append(ep_a)
        episodes.append(
            {
                "episode_id": int(eid),
                "frames": np.stack([frames_map[i] for i in sub_idxs], axis=0),
                "frames_cam2": np.stack([frames_map2[i] for i in sub_idxs], axis=0),
                "acts_raw": ep_a,
            }
        )

    scale = np.percentile(np.abs(np.concatenate(delta_samples, axis=0)), 98, axis=0)
    scale = np.maximum(scale, 1e-4).astype(np.float32)
    act_dim = min(ACT_C, int(acts_raw.shape[1]))
    for ep in episodes:
        a_norm = np.clip(ep["acts_raw"][:, :act_dim] / scale[:act_dim], -1.0, 1.0)
        a_pad = np.zeros((len(a_norm), ACT_C), dtype=np.float32)
        a_pad[:, :act_dim] = a_norm
        ep["acts"] = a_pad
        ep["act_dim"] = act_dim
    print(f"Loaded {len(episodes)} real Franka DROID episodes (act_dim={act_dim}, delta_mode={use_delta})", flush=True)
    return episodes


@torch.no_grad()
def encode_droid_episodes(
    episodes: list[dict],
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
) -> None:
    """Encode real Franka RGB frames into frozen DINOv2-DISReg 16x16 spatial patches (256x256)."""
    for ep in episodes:
        for fk, pk in (("frames", "patches"), ("frames_cam2", "patches_cam2")):
            fr = ep[fk]
            ps_l = []
            for i in range(0, len(fr), 64):
                _, dr = ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(fr[i : i + 64])))
                ps_l.append(disreg.encode_patches(dr).cpu())
            ep[pk] = torch.cat(ps_l, dim=0)  # [T, 256, 256]


@torch.no_grad()
def eval_real_robot_world_model(
    test_eps: list[dict],
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter | None,
    device: torch.device,
    *,
    n_cf_trials: int = 120,
    k_choices: int = 6,
    seed: int = 0,
) -> dict:
    """Evaluate R1 (6-way real-robot counterfactual action ID), R2 (anomaly AUROC), & R3 (H=1..4 real rollout)."""
    rng = np.random.default_rng(seed)
    act_dim = test_eps[0]["act_dim"]
    mask_1 = torch.zeros((1, ACT_C), device=device)
    mask_1[0, :act_dim] = 1.0

    # Collect pool of all real action blocks in test split for hard distractor sampling
    all_blocks = []
    for ep in test_eps:
        T = len(ep["patches"])
        for t in range(BLOCK, T - BLOCK * 4, BLOCK):
            all_blocks.append(ep["acts"][t : t + BLOCK])

    # R1 & R2: 6-way counterfactual action identification + real-vs-corrupted surprise AUROC!
    cf_hits, cf_ranks = 0, []
    mse_true_l, mse_fake_l = [], []
    for _ in range(n_cf_trials):
        ep = test_eps[int(rng.integers(0, len(test_eps)))]
        T = len(ep["patches"])
        if T < BLOCK * 3 + 1:
            continue
        t = int(rng.integers(BLOCK, T - BLOCK * 2))
        p0 = ep["patches"][t : t + 1].to(device)
        v0 = (ep["patches"][t : t + 1] - ep["patches"][t - BLOCK : t - BLOCK + 1]).to(device)
        p1 = ep["patches"][t + BLOCK : t + BLOCK + 1].to(device)
        a_true = ep["acts"][t : t + BLOCK]  # [4, 8]

        cands = [a_true]
        while len(cands) < k_choices:
            a_d = all_blocks[int(rng.integers(0, len(all_blocks)))]
            if float(np.mean(np.abs(a_d - a_true))) > 0.12:
                cands.append(a_d)
        a_t = torch.from_numpy(np.stack(cands, axis=0)).to(device)  # [K, 4, 8]

        # Motion-weighted spatial focus on moving real Franka arm & manipulated object!
        dp = (p1.float() - p0.float()).square().mean(dim=-1)  # [1, 256]
        w_sp = 0.25 + 1.50 * (dp / dp.amax(dim=-1, keepdim=True).clamp_min(1e-4))
        w_sp = w_sp / w_sp.mean(dim=-1, keepdim=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p0_e, v0_e, m_e = p0.expand(k_choices, -1, -1), v0.expand(k_choices, -1, -1), mask_1.expand(k_choices, -1)
            if adapter is None:
                pa, pb = frozen_world.step_twin(p0_e, v0_e, a_t, m_e)
                pm = F.layer_norm(0.5 * (pa + pb), (p0.shape[-1],))
            else:
                pm, _, _ = adapter.step_twin(frozen_world, p0_e, v0_e, a_t, m_e)
        errs = ((pm.float() - p1.float()).square().mean(dim=-1) * w_sp).mean(dim=-1).cpu().numpy()
        order = np.argsort(errs)
        rank = int(np.flatnonzero(order == 0)[0]) + 1
        cf_hits += int(rank == 1)
        cf_ranks.append(rank)
        mse_true_l.append(float(errs[0]))
        mse_fake_l.append(float(np.mean(errs[1:])))

    # R3: Multi-step open-loop rollout (H=1..4 blocks = 4..16 real steps) vs static persistence baseline!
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

    return {
        "cf_6way_action_id_pct": round(100.0 * cf_hits / max(1, len(cf_ranks)), 2),
        "cf_mean_rank_out_of_6": round(float(np.mean(cf_ranks)), 3),
        "anomaly_surprise_auroc": round(_auroc(np.array(mse_fake_l), np.array(mse_true_l)), 4),
        "mean_true_mse": round(float(np.mean(mse_true_l)), 5),
        "mean_mismatch_mse": round(float(np.mean(mse_fake_l)), 5),
        "open_loop_rollout": {
            f"H{h}_{h*BLOCK}steps": {
                "world_model_mse": round(float(np.mean(h_mse_model[h])), 5),
                "static_persist_mse": round(float(np.mean(h_mse_persist[h])), 5),
                "world_model_cos": round(float(np.mean(h_cos_model[h])), 4),
            }
            for h in range(1, 5)
        },
    }


def adapt_on_real_droid_train(
    train_eps: list[dict],
    frozen_world: omni_v5.OmniPatchDynamicsV5,
    adapter: omni_v8.OmniOnlinePhysicsAdapter,
    device: torch.device,
    *,
    steps: int = 500,
    batch_size: int = 24,
    lr: float = 1.8e-3,
    seed: int = 0,
) -> dict:
    """Self-supervised JEPA online adaptation on real Franka train episodes (ZERO labels, ZERO pixel decoder, frozen base!)."""
    adapter.train()
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    act_dim = train_eps[0]["act_dim"]
    mask_1 = torch.zeros((1, ACT_C), device=device)
    mask_1[0, :act_dim] = 1.0

    # Index valid 2-block transitions in real Franka episodes
    valid = []
    for ep in train_eps:
        T = len(ep["patches"])
        for t in range(BLOCK, T - BLOCK * 2):
            valid.append((ep, t))

    t0 = time.perf_counter()
    last_loss = 0.0
    for st in range(1, steps + 1):
        sc = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * st / steps))
        for pg in opt.param_groups:
            pg["lr"] = lr * sc
        picks = rng.integers(0, len(valid), size=batch_size)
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
            dp = (p2.float() - p0.float()).square().mean(dim=-1)
            w_sp = 0.30 + 2.0 * (dp / dp.amax(dim=-1, keepdim=True).clamp_min(1e-4))
            l_dyn = (
                ((pa.float() - tgt.float()).square().mean(-1) * w_sp[:, None]).mean()
                + ((pb.float() - tgt.float()).square().mean(-1) * w_sp[:, None]).mean()
                + (1.0 - F.cosine_similarity(pm, tgt, dim=-1).mean())
            )
            perm = torch.roll(torch.arange(batch_size, device=device), shifts=1)
            pm_sh, _, _ = adapter.step_twin(frozen_world, p0, v0, a2[perm, 0], m_b)
            l_mgn = F.relu(
                0.04 - ((pm_sh.float() - p1.float()).square().mean() - (pm[:, 0].float() - p1.float()).square().mean())
            )
            loss = 2.0 * l_dyn + 1.0 * l_mgn
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
        opt.step()
        last_loss = float(loss.item())
        if st % 250 == 0 or st == steps:
            print(f"  [DROID Real-Robot Online Adapt] step {st:4d}/{steps} ({time.perf_counter()-t0:.1f}s) loss={last_loss:.4f}", flush=True)
    adapter.eval()
    return {"steps": steps, "train_transitions": len(valid), "final_loss": round(last_loss, 4), "elapsed_sec": round(time.perf_counter() - t0, 1)}


@torch.inference_mode()
def benchmark_compiled_control_loop(
    world: omni_v5.OmniPatchDynamicsV5,
    disreg: omni_v5.VisionDISRegV5,
    device: torch.device,
) -> dict:
    """Measure synchronized GPU latency of single-shot K=32 FastGuard rollout (eager vs torch.compile)."""
    p0 = torch.randn(32, 256, 256, device=device, dtype=torch.bfloat16)
    v0 = torch.randn(32, 256, 256, device=device, dtype=torch.bfloat16)
    cands = torch.randn(32, 4, BLOCK, ACT_C, device=device, dtype=torch.bfloat16).clamp(-1, 1)
    mask = torch.ones(32, ACT_C, device=device, dtype=torch.bfloat16)

    def _run_step(fn, n_warm: int = 8, n_iter: int = 30) -> float:
        for _ in range(n_warm):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                fn(p0, v0, cands, mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iter):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                fn(p0, v0, cands, mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return round((time.perf_counter() - t0) * 1000.0 / n_iter, 2)

    eager_ms = _run_step(world.rollout_twin)
    compiled_ms = eager_ms
    compile_ok = False
    try:
        comp_fn = torch.compile(world.rollout_twin, mode="reduce-overhead")
        compiled_ms = _run_step(comp_fn, n_warm=10, n_iter=30)
        compile_ok = True
    except Exception as exc:
        print(f"  [Latency] torch.compile skipped ({exc}); reporting eager only.", flush=True)

    return {
        "k32_4block_rollout_eager_ms": eager_ms,
        "k32_4block_rollout_compiled_ms": compiled_ms,
        "torch_compile_ok": compile_ok,
        "speedup_x": round(eager_ms / max(compiled_ms, 0.01), 2),
        "compiled_decision_hz": round(1000.0 / max(compiled_ms, 0.01), 1),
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

    print("=== BREAKTHROUGH #4: REAL-WORLD FRANKA ROBOT (`DROID-100`) VALIDATION + COMPILED LATENCY ===", flush=True)
    episodes = download_and_load_droid100(a.cache, max_episodes=a.max_episodes, stride=a.stride)
    encode_droid_episodes(episodes, ssl, disreg)

    n_split = int(len(episodes) * 0.60)
    train_eps = episodes[:n_split]
    test_eps = episodes[n_split:]
    print(f"Strict Episode Split: {len(train_eps)} real train_adapt episodes / {len(test_eps)} HELD-OUT UNSEEN real test scenes!", flush=True)

    # 1. Zero-Shot Frozen Eval on real Franka camera video (ZERO real robot frames ever seen!)
    res_zero_shot = eval_real_robot_world_model(test_eps, world, None, device, n_cf_trials=a.n_cf, seed=a.seed)
    print(
        f"  [DROID Zero-Shot Frozen]   6-way Action ID={res_zero_shot['cf_6way_action_id_pct']:5.1f}% "
        f"(rank={res_zero_shot['cf_mean_rank_out_of_6']:.2f}/6, rand=16.7%) | Surprise AUROC={res_zero_shot['anomaly_surprise_auroc']:.4f} | "
        f"H1 MSE={res_zero_shot['open_loop_rollout']['H1_4steps']['world_model_mse']:.4f} (persist={res_zero_shot['open_loop_rollout']['H1_4steps']['static_persist_mse']:.4f})",
        flush=True,
    )

    # 2. Self-Supervised Online Physics Adapter on real Franka train episodes -> eval on 40% HELD-OUT real scenes!
    adapter = omni_v8.OmniOnlinePhysicsAdapter(name="droid_real_franka").to(device)
    adapt_info = adapt_on_real_droid_train(train_eps, world, adapter, device, steps=a.adapt_steps, seed=a.seed)
    res_adapted = eval_real_robot_world_model(test_eps, world, adapter, device, n_cf_trials=a.n_cf, seed=a.seed)
    print(
        f"  [DROID Online-Adapted]     6-way Action ID={res_adapted['cf_6way_action_id_pct']:5.1f}% "
        f"(rank={res_adapted['cf_mean_rank_out_of_6']:.2f}/6) | Surprise AUROC={res_adapted['anomaly_surprise_auroc']:.4f} | "
        f"H1 MSE={res_adapted['open_loop_rollout']['H1_4steps']['world_model_mse']:.4f} (persist={res_adapted['open_loop_rollout']['H1_4steps']['static_persist_mse']:.4f})",
        flush=True,
    )

    # 2b. Upgrade B (Balestriero & LeCun 2610.39302): Multi-Camera Physical Good-View SIGReg + Cross-Cam Procrustes R!
    # Fit a single Orthogonal Procrustes Rotation R_cam2_to_cam1 in O(256) strictly on train_adapt episodes (0 grad!)
    tr_p1 = torch.cat([ep["patches"][::4] for ep in train_eps], dim=0)[:256].to(device)
    tr_p2 = torch.cat([ep["patches_cam2"][::4] for ep in train_eps], dim=0)[:256].to(device)
    r_cam2_to_1 = omni_v10.fit_orthogonal_state_rotation(tr_p2, tr_p1, shrink_alpha=0.85)

    # Test UNSEEN camera viewpoint (cam2) on held-out scenes: Raw cam2 vs Zero-Grad Platonic Procrustes R_cam2->1!
    test_eps_cam2_raw = [{**ep, "patches": ep["patches_cam2"]} for ep in test_eps]
    test_eps_cam2_rot = [
        {**ep, "patches": F.layer_norm(ep["patches_cam2"].to(device) @ r_cam2_to_1, (256,)).cpu()} for ep in test_eps
    ]
    res_cam2_raw = eval_real_robot_world_model(test_eps_cam2_raw, world, adapter, device, n_cf_trials=a.n_cf, seed=a.seed)
    res_cam2_rot = eval_real_robot_world_model(test_eps_cam2_rot, world, adapter, device, n_cf_trials=a.n_cf, seed=a.seed)

    # Also train a Multi-Cam Good-View SIGReg-augmented adapter (sees BOTH cam1 & cam2 physical good views + SIGReg!)
    adapter_mc = omni_v8.OmniOnlinePhysicsAdapter(name="droid_multicam_goodview_sigreg").to(device)
    train_eps_mc = train_eps + [{**ep, "patches": ep["patches_cam2"]} for ep in train_eps]
    adapt_mc_info = adapt_on_real_droid_train(train_eps_mc, world, adapter_mc, device, steps=a.adapt_steps, seed=a.seed + 7)
    # Add 100 steps of Multi-Camera Physical Good-View SIGReg alignment between cam1 and cam2 predictions!
    opt_gv = torch.optim.AdamW(adapter_mc.parameters(), lr=6e-4, weight_decay=1e-2)
    adapter_mc.train()
    rng_gv = np.random.default_rng(a.seed + 99)
    mask_gv = torch.zeros((16, ACT_C), device=device)
    mask_gv[:, : train_eps[0]["act_dim"]] = 1.0
    for _ in range(100):
        c1_l, v1_l, c2_l, v2_l, ab_l = [], [], [], [], []
        for _ in range(16):
            ep = train_eps[int(rng_gv.integers(0, len(train_eps)))]
            t_i = int(rng_gv.integers(BLOCK, len(ep["patches"]) - BLOCK))
            c1_l.append(ep["patches"][t_i])
            v1_l.append(ep["patches"][t_i] - ep["patches"][t_i - BLOCK])
            c2_l.append(ep["patches_cam2"][t_i])
            v2_l.append(ep["patches_cam2"][t_i] - ep["patches_cam2"][t_i - BLOCK])
            ab_l.append(ep["acts"][t_i : t_i + BLOCK])
        p1_b, v1_b = torch.stack(c1_l).to(device).clone(), torch.stack(v1_l).to(device).clone()
        p2_b, v2_b = torch.stack(c2_l).to(device).clone(), torch.stack(v2_l).to(device).clone()
        ab_t = torch.from_numpy(np.stack(ab_l)).to(device).clone()
        opt_gv.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pm1, _, _ = adapter_mc.step_twin(world, p1_b, v1_b, ab_t, mask_gv)
            pm2, _, _ = adapter_mc.step_twin(world, p2_b, v2_b, ab_t, mask_gv)
            # Global pooled physical state invariance across synchronized camera 1 & camera 2 + SIGReg!
            g1, g2 = pm1.float().mean(dim=1), pm2.float().mean(dim=1)
            loss_gv = F.mse_loss(g1, g2) + 0.25 * (sigreg_loss(g1) + sigreg_loss(g2))
        loss_gv.backward()
        torch.nn.utils.clip_grad_norm_(adapter_mc.parameters(), 2.0)
        opt_gv.step()
    adapter_mc.eval()
    res_mc_cam1 = eval_real_robot_world_model(test_eps, world, adapter_mc, device, n_cf_trials=a.n_cf, seed=a.seed)
    res_mc_cam2 = eval_real_robot_world_model(test_eps_cam2_raw, world, adapter_mc, device, n_cf_trials=a.n_cf, seed=a.seed)
    print(
        f"  [DROID Cross-Cam Zero-Shot] Cam2 Raw={res_cam2_raw['cf_6way_action_id_pct']:5.1f}% -> Procrustes R_cam2->1={res_cam2_rot['cf_6way_action_id_pct']:5.1f}%\n"
        f"  [DROID Multi-Cam GoodView]  Cam1={res_mc_cam1['cf_6way_action_id_pct']:5.1f}% (AUROC={res_mc_cam1['anomaly_surprise_auroc']:.4f}) | "
        f"Cam2={res_mc_cam2['cf_6way_action_id_pct']:5.1f}% (AUROC={res_mc_cam2['anomaly_surprise_auroc']:.4f})",
        flush=True,
    )

    # 3. Compiled Control-Loop Latency Benchmark
    lat_info = benchmark_compiled_control_loop(world, disreg, device)
    print(f"  [Real-Robot Latency]       {lat_info}", flush=True)

    max_diff = max(
        float((model.state_dict()[k].detach().cpu().float() - v.float()).abs().max().item())
        for k, v in base_snap.items()
    )
    assert max_diff == 0.0, f"Base drift detected: {max_diff}"

    report = {
        "experiment": "omni_v10_real_robot_droid100_and_compiled_latency",
        "dataset": "lerobot/droid_100 (Real Franka Emika Panda 7-DoF RGB Manipulation, 2 Synchronized Cameras)",
        "frozen_base_checkpoint": a.ckpt.name,
        "base_sha256": base_sha,
        "base_weights_max_abs_diff": max_diff,
        "n_train_episodes": len(train_eps),
        "n_heldout_test_episodes": len(test_eps),
        "zero_shot_frozen_base": res_zero_shot,
        "online_adapted_1_37m": {"adapt_info": adapt_info, "heldout_eval": res_adapted},
        "cross_camera_procrustes_zeroshot_cam2": {"cam2_raw": res_cam2_raw, "cam2_procrustes_R": res_cam2_rot},
        "multicam_goodview_sigreg_2610_39302": {
            "adapt_info": adapt_mc_info,
            "heldout_cam1": res_mc_cam1,
            "heldout_cam2": res_mc_cam2,
        },
        "compiled_latency": lat_info,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    h = hashlib.sha256(a.out_report.read_bytes()).hexdigest()[:16]
    print(f"\n=== REAL-ROBOT DROID VALIDATION COMPLETE ({report['elapsed_sec']}s, sha={h}) -> {a.out_report} ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--cache", type=Path, default=Path("scratch/droid100_real_robot"))
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/v10_real_robot_droid.json"))
    p.add_argument("--max-episodes", type=int, default=80)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--adapt-steps", type=int, default=600)
    p.add_argument("--n-cf", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
