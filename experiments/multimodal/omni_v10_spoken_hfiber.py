"""Breakthrough #3: Spoken-H-Fiber — Goal-Image-Free Multi-Step Closed-Loop Physical Control from Raw 16 kHz Speech!

ZERO Whisper, ZERO ASR, ZERO CLIP/SigLIP, ZERO LLM, ZERO Pixel Decoder, ZERO Audio Training on Simulators,
and ZERO Goal Image at Test Time!

How it works:
  1. Trains a compact Spatial Cross-Modal Goal Energy Head `SpatialSpokenGoalEnergyV10` (~0.7M params) strictly on
     clean TRAIN simulator frames paired ONLY with frozen RoBERTa + OmniGroundingV5 text descriptions of spatial
     target regions ("top left", "top right", "bottom left", "bottom right").
  2. At test time, receives ONLY a raw 16 kHz spoken audio waveform (NO text, NO goal image!).
     Raw audio -> frozen WavLM-Large -> frozen OmniGroundingV5 -> frozen SpokenCOCO ConeBridge -> `k_speech [512]`.
  3. Runs multi-step receding-horizon world-model CEM (`H=6` blocks = 24 steps, `K=192`) directly minimizing
     `E_goal(p_hat_t, k_speech) + lam_u * epistemic` in frozen `OmniPatchDynamicsV5` latent space!
  4. Evaluates:
     - TwoRoom Goal-Image-Free Spoken Navigation (including cross-room doorway traversal!)
     - TwoRoom 2-Stage Sequential Spoken Missions ("first quadrant A, then quadrant B" in ONE continuous episode!)
     - PushT Goal-Image-Free Spoken Block-Pushing (moving the T-block toward the spoken target quadrant!)
     - Strict Causal Controls: Text Oracle upper bound + Opposite-Quadrant Spoken Audio negative control!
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
from torch import Tensor, nn
from torch.nn import functional as F

from fiber.data import Archive
from fiber.evaluate import close_env, make_env
from fiberjepa import omni_v5, omni_v6

from . import goal_run
from .omni_v6_fit_video_lang import _encode_wav_list
from .omni_v7_spoken_bridge import _extract_xy, _synth_espeak, apply_cone_bridge, load_bridge

BLOCK = 4
ACT_C = 8

# Quadrant 0: top-left (x < mid, y < mid), 1: top-right (x >= mid, y < mid),
# Quadrant 2: bottom-left (x < mid, y >= mid), 3: bottom-right (x >= mid, y >= mid).
TRAIN_TEXT_TEMPLATES = {
    0: (
        "top left",
        "up left",
        "upper left corner",
        "move to the top left",
        "top left side",
        "upper left region",
        "go to the upper left",
    ),
    1: (
        "top right",
        "up right",
        "upper right corner",
        "move to the top right",
        "top right side",
        "upper right region",
        "go to the upper right",
    ),
    2: (
        "bottom left",
        "down left",
        "lower left corner",
        "move to the bottom left",
        "bottom left side",
        "lower left region",
        "go to the lower left",
    ),
    3: (
        "bottom right",
        "down right",
        "lower right corner",
        "move to the bottom right",
        "bottom right side",
        "lower right region",
        "go to the lower right",
    ),
}

# Held-out natural spoken test sentences (NEVER seen verbatim during training, spoken by unseen voices!)
EVAL_SPOKEN_PHRASES = {
    0: ("head into the top left area", "go toward the upper left corner", "reach the top left"),
    1: ("head into the top right area", "go toward the upper right corner", "reach the top right"),
    2: ("head into the bottom left area", "go toward the lower left corner", "reach the bottom left"),
    3: ("head into the bottom right area", "go toward the lower right corner", "reach the bottom right"),
}

OPPOSITE_QUAD = {0: 3, 1: 2, 2: 1, 3: 0}


class SpatialSpokenGoalEnergyV10(nn.Module):
    """Spatial-preserving (4x4 flatten, NO global avg pool!) cross-modal goal energy head: E(p_spatial, k_lang)."""

    def __init__(self, patch_dim: int = 256, lang_dim: int = 512):
        super().__init__()
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(patch_dim, 128, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 64, 3, stride=2, padding=1, bias=False),  # 4x4 exact spatial geometry preserved!
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Flatten(),  # 1024
        )
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 512),
            nn.SiLU(),
            nn.Linear(512, lang_dim),
        )
        self.lang_proj = nn.Sequential(
            nn.LayerNorm(lang_dim),
            nn.Linear(lang_dim, lang_dim),
            nn.SiLU(),
            nn.Linear(lang_dim, lang_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_state(self, p_spatial: Tensor) -> Tensor:
        b, _, d = p_spatial.shape
        g = p_spatial.transpose(1, 2).reshape(b, d, 16, 16)
        return F.normalize(self.vis_proj(self.spatial_conv(g)).float(), dim=-1)

    def encode_lang(self, k_lang: Tensor) -> Tensor:
        # Residual projection preserves frozen SpokenCOCO audio<->text alignment!
        return F.normalize(k_lang.float() + 0.35 * self.lang_proj(k_lang.float()), dim=-1)

    def energy(self, p_spatial: Tensor, k_lang: Tensor) -> Tensor:
        """Lower energy = closer visual state to spoken/written spatial goal (`-cos(v, l)` in [-1, 1])."""
        zv = self.encode_state(p_spatial)
        zl = self.encode_lang(k_lang)
        return -(zv * zl).sum(dim=-1)


def _quadrant_from_xy(xy: np.ndarray, mid_xy: np.ndarray) -> int:
    qx = 1 if float(xy[0]) >= float(mid_xy[0]) else 0
    qy = 1 if float(xy[1]) >= float(mid_xy[1]) else 0
    return qy * 2 + qx


def _target_center_xy(quad: int, lo_xy: np.ndarray, hi_xy: np.ndarray) -> np.ndarray:
    cx = (lo_xy[0] + 0.25 * (hi_xy[0] - lo_xy[0])) if (quad % 2 == 0) else (lo_xy[0] + 0.75 * (hi_xy[0] - lo_xy[0]))
    cy = (lo_xy[1] + 0.25 * (hi_xy[1] - lo_xy[1])) if (quad < 2) else (lo_xy[1] + 0.75 * (hi_xy[1] - lo_xy[1]))
    return np.array([cx, cy], dtype=np.float32)


def _extract_object_xy(domain: str, info: dict, sim) -> np.ndarray:
    """In TwoRoom track agent xy; in PushT track T-block xy (true manipulation goal!)."""
    if domain == "pusht":
        if hasattr(sim, "block") and hasattr(sim.block, "position"):
            return np.asarray(sim.block.position, dtype=np.float32)[:2]
        if "state" in info and len(info["state"]) >= 4:
            return np.asarray(info["state"][2:4], dtype=np.float32)
    return _extract_xy(info, sim)


def train_spatial_goal_energy(
    a: argparse.Namespace,
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    gr: omni_v5.OmniGroundingV5,
    device: torch.device,
) -> tuple[SpatialSpokenGoalEnergyV10, dict[str, dict[str, np.ndarray]], dict]:
    """Train SpatialSpokenGoalEnergyV10 strictly on TRAIN sim frames + frozen text keys (ZERO audio in training!)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(a.seed + 101)

    # Encode all training text templates strictly with frozen RoBERTa + OmniGroundingV5
    txt_bank: dict[int, Tensor] = {}
    with torch.no_grad():
        for q_id, phs in TRAIN_TEXT_TEMPLATES.items():
            lm_t, sq_t = ssl.encode_text_strings(list(phs), segs=32)
            kt, _, _ = gr.encode_text_feats(lm_t, sq_t)
            txt_bank[q_id] = F.normalize(kt.float(), dim=-1)

    p_list, q_list = [], []
    bounds: dict[str, dict[str, np.ndarray]] = {}
    for dom in ("tworoom", "pusht"):
        with Archive(dom, root=a.data) as db:
            rows = db.episodes.windows(horizon=1, history=0, split="train")
            # Extract spatial coordinates strictly from train rows!
            if dom == "tworoom":
                all_xy = np.asarray(db._f["proprio"][rows][:, :2], dtype=np.float32)
            else:
                # PushT state = [agent_x, agent_y, block_x, block_y, ...] -> use block_xy (2:4)!
                all_xy = np.asarray(db._f["state"][rows][:, 2:4], dtype=np.float32)
            lo = np.percentile(all_xy, 5, axis=0)
            hi = np.percentile(all_xy, 95, axis=0)
            mid = 0.5 * (lo + hi)
            bounds[dom] = {"lo": lo, "hi": hi, "mid": mid}

            # Sample balanced frames across all 4 quadrants (strictly TRAIN split!)
            pick_idx = rng.choice(len(rows), size=min(a.n_train_per_dom, len(rows)), replace=False)
            pick_rows = rows[pick_idx]
            pick_xy = all_xy[pick_idx]
            for i in range(0, len(pick_rows), 64):
                sl = slice(i, i + 64)
                fr = db.frames(pick_rows[sl])
                with torch.no_grad():
                    _, dr = ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(fr)))
                    ps = disreg.encode_patches(dr).cpu()
                for j in range(len(ps)):
                    p_list.append(ps[j])
                    q_list.append(_quadrant_from_xy(pick_xy[i + j], mid))

    p_all = torch.stack(p_list, dim=0)
    q_all = np.asarray(q_list, dtype=np.int64)
    head = SpatialSpokenGoalEnergyV10(patch_dim=256, lang_dim=512).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=1e-2)

    print(
        f"Training SpatialSpokenGoalEnergyV10 ({sum(p.numel() for p in head.parameters()):,} params) "
        f"on {len(p_all)} clean TRAIN frames + TEXT ONLY (ZERO audio in training!, {a.steps} steps)...",
        flush=True,
    )
    last_acc = 0.0
    for st in range(1, a.steps + 1):
        sc = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * st / a.steps))
        for pg in opt.param_groups:
            pg["lr"] = a.lr * sc
        idx = rng.integers(0, len(p_all), size=128)
        pb = p_all[idx].to(device)
        qb = torch.from_numpy(q_all[idx]).to(device)

        # Pick one random text template per quadrant for crisp 4-way semantic contrast!
        k_quads = torch.stack(
            [txt_bank[q][int(rng.integers(0, len(txt_bank[q])))] for q in range(4)], dim=0
        ).to(device)  # [4, 512]
        # Mild spherical Gaussian noise (sigma=0.10) ensures smooth transfer to cone-bridged speech!
        k_noisy = F.normalize(k_quads + 0.10 * torch.randn_like(k_quads), dim=-1)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            zv = head.encode_state(pb + 0.02 * torch.randn_like(pb))  # [B, 512]
            zl = head.encode_lang(k_noisy)  # [4, 512]
            scale = head.logit_scale.exp().clamp(2.0, 35.0)
            logits = (zv @ zl.T) * scale  # [B, 4]
            loss = F.cross_entropy(logits, qb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()
        last_acc = float((logits.argmax(dim=-1) == qb).float().mean().item() * 100.0)
        if st % 400 == 0 or st == a.steps:
            print(f"  [Spoken-Goal-Energy] step {st:4d}/{a.steps} ({time.perf_counter()-t0:.1f}s) loss={loss.item():.4f} quad_acc={last_acc:.1f}%", flush=True)

    head.eval()
    return head, bounds, {"train_frames": len(p_all), "steps": a.steps, "final_train_quad_acc": round(last_acc, 2)}


@torch.no_grad()
def plan_goal_free_spoken_cem(
    world: omni_v5.OmniPatchDynamicsV5,
    energy_head: SpatialSpokenGoalEnergyV10,
    p0: Tensor,
    vel0: Tensor,
    k_speech: Tensor,
    mask: Tensor,
    *,
    k_samples: int = 192,
    rounds: int = 3,
    horizon_blocks: int = 6,
    lam_u: float = 0.25,
) -> np.ndarray:
    """Multi-Step Closed-Loop World-Model CEM driven PURELY by raw spoken audio key `k_speech` (ZERO goal image!)."""
    dev = p0.device
    dct = omni_v5.dct_basis(BLOCK, device=dev)
    fdecay = torch.exp(-0.22 * torch.arange(BLOCK, device=dev, dtype=torch.float32))

    def _smooth(shape: tuple[int, ...], sig: float) -> Tensor:
        z = torch.randn(shape, device=dev) * fdecay[None, None, :, None]
        return torch.einsum("tk,nhkd->nhtd", dct, z) * sig

    cands = _smooth((k_samples, horizon_blocks, BLOCK, ACT_C), 0.80).clamp(-1.0, 1.0)
    for i_a, ang in enumerate(np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)):
        cands[i_a, :, :, 0] = 0.90 * math.cos(ang)
        cands[i_a, :, :, 1] = 0.90 * math.sin(ang)
    cands = cands * mask[None, None, :]

    p0_e = p0.expand(k_samples, -1, -1)
    v0_e = vel0.expand(k_samples, -1, -1)
    m_e = mask.expand(k_samples, -1)
    zl = energy_head.encode_lang(k_speech[None]).expand(k_samples * horizon_blocks, -1)

    best_act0 = cands[0, 0]
    for rd in range(rounds):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            pm, pa, pb = world.rollout_twin(p0_e, v0_e, cands, m_e)
            zv = energy_head.encode_state(pm.reshape(k_samples * horizon_blocks, 256, -1))
            e_all = -(zv * zl).sum(dim=-1).reshape(k_samples, horizon_blocks)  # lower = closer to spoken goal!
        ep_u = (pa.float() - pb.float()).square().mean(dim=(1, 2, 3))
        cost = 0.65 * e_all[:, -1] + 0.35 * e_all.amin(dim=-1) + lam_u * ep_u
        top_i = cost.argsort()[:20]
        elites = cands[top_i]
        best_act0 = elites[0, 0]
        if rd + 1 < rounds:
            we = torch.softmax(-10.0 * (cost[top_i] - cost[top_i[:1]]), dim=0)
            mu = (elites * we[:, None, None, None]).sum(dim=0)
            sd = (((elites - mu[None]).square() * we[:, None, None, None]).sum(dim=0)).sqrt().clamp(0.06, 0.50)
            n_keep = 8
            drawn = (mu[None] + _smooth((k_samples - n_keep, horizon_blocks, BLOCK, ACT_C), 0.85) * sd[None]).clamp(-1.0, 1.0)
            cands = torch.cat((elites[:n_keep], drawn), dim=0) * mask[None, None, :]

    return best_act0[:, :2].detach().cpu().numpy().astype(np.float32)


def run(a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    bundle = omni_v6.load(a.ckpt, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    ssl.load_vision()
    ssl.load_audio()
    ssl.load_text()
    disreg = bundle.model.omni5.vision_disreg.eval()
    world = bundle.model.omni5.world.eval()
    gr = bundle.model.omni5.grounding.eval()
    bridge = load_bridge(a.bridge, device)

    print("=== BREAKTHROUGH #3: SPOKEN-H-FIBER (GOAL-IMAGE-FREE MULTI-STEP RAW SPEECH CONTROL!) ===", flush=True)
    energy_head, bounds, train_info = train_spatial_goal_energy(a, ssl, disreg, gr, device)

    # Encode unseen-voice raw 16 kHz spoken audio test commands (ZERO Whisper, ZERO text at test time!)
    has_espeak = (a.espeak_root is not None and (a.espeak_root / "bin" / "espeak-ng").exists()) or (
        subprocess.run(["which", "espeak-ng"], capture_output=True).returncode == 0
    )
    assert has_espeak, "espeak-ng required to synthesize unseen-voice 16 kHz spoken test waveforms!"
    spoken_keys: dict[int, Tensor] = {}
    text_oracle_keys: dict[int, Tensor] = {}
    with torch.no_grad():
        for q_id, phs in EVAL_SPOKEN_PHRASES.items():
            wavs = []
            for v in ("en-gb", "en-us+f3", "en-us+m2"):
                wavs.extend(_synth_espeak(list(phs), a.espeak_root, voice=v))
            ka = _encode_wav_list(ssl, gr, wavs, segs=48)
            spoken_keys[q_id] = apply_cone_bridge(ka, bridge)
            lm_t, sq_t = ssl.encode_text_strings(list(phs), segs=32)
            kt, _, _ = gr.encode_text_feats(lm_t, sq_t)
            text_oracle_keys[q_id] = F.normalize(kt.float(), dim=-1)

    # Encode 100% REAL UNSEEN HUMAN compound spoken commands from Speech Commands TEST split ("up"+"left", etc.)!
    human_keys: dict[int, Tensor] = {}
    if a.speech_npz.exists():
        with np.load(a.speech_npz, allow_pickle=False) as z:
            # sc_dir_test_wavs: 0=right, 1=left, 2=down, 3=up
            raw_d = {d: [z[f"w{d}"][j, : int(z[f"l{d}"][j])] for j in range(min(12, len(z[f"l{d}"])))] for d in range(4)}
        sil = np.zeros(1600, dtype=np.float32)  # 0.1s natural pause
        # Quad 0=top-left (up+left: 3,1), 1=top-right (up+right: 3,0), 2=bottom-left (down+left: 2,1), 3=bottom-right (down+right: 2,0)
        q_pairs = {0: (3, 1), 1: (3, 0), 2: (2, 1), 3: (2, 0)}
        with torch.no_grad():
            for q_id, (v_id, h_id) in q_pairs.items():
                hwavs = [np.concatenate([raw_d[v_id][j], sil, raw_d[h_id][j]]) for j in range(min(len(raw_d[v_id]), len(raw_d[h_id])))]
                ka_h = _encode_wav_list(ssl, gr, hwavs, segs=48)
                human_keys[q_id] = apply_cone_bridge(ka_h, bridge)
        print("Encoded 100% REAL unseen human compound spoken commands (up/down + left/right)!", flush=True)

    mask = torch.zeros((1, ACT_C), device=device)
    mask[0, :2] = 1.0

    def _eval_domain(domain: str, mode: str, *, n_blocks: int = 10) -> dict:
        with Archive(domain, root=a.data) as db:
            rows = goal_run.rows(db, "dev")[: a.n]
            rng = np.random.default_rng(202642)
            sim = make_env(domain)
            lo, hi, mid = bounds[domain]["lo"], bounds[domain]["hi"], bounds[domain]["mid"]
            hits, dist_red = 0, []
            try:
                for idx_ep, row_i in enumerate(rows):
                    db.configure(sim, int(row_i), goal_run.OFFSET, goal_run.BASE + idx_ep)
                    cur_rgb = sim.render()
                    # Determine initial quadrant & pick a DIFFERENT target quadrant (forces real multi-step traversal!)
                    start_state_k = "proprio" if domain == "tworoom" else "state"
                    raw_s = np.asarray(db._f[start_state_k][int(row_i)], dtype=np.float32)
                    xy0 = raw_s[:2] if domain == "tworoom" else raw_s[2:4]
                    q0 = _quadrant_from_xy(xy0, mid)
                    target_q = (q0 + 1 + (idx_ep % 3)) % 4  # guaranteed different quadrant (often across doorway!)
                    tgt_c = _target_center_xy(target_q, lo, hi)
                    d0 = float(np.linalg.norm(xy0 - tgt_c))

                    if mode == "zero_shot_raw_speech":
                        k_cmd = spoken_keys[target_q][int(rng.integers(0, len(spoken_keys[target_q])))]
                    elif mode == "zero_shot_real_human_speech" and target_q in human_keys:
                        k_cmd = human_keys[target_q][int(rng.integers(0, len(human_keys[target_q])))]
                    elif mode == "text_oracle":
                        k_cmd = text_oracle_keys[target_q][int(rng.integers(0, len(text_oracle_keys[target_q])))]
                    else:  # opposite_speech_control
                        oq = OPPOSITE_QUAD[target_q]
                        k_cmd = spoken_keys[oq][int(rng.integers(0, len(spoken_keys[oq])))]

                    p_prev = None
                    xy_cur = xy0.copy()
                    reached = False
                    for _ in range(n_blocks):
                        with torch.no_grad():
                            _, dc = ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(cur_rgb))[None])
                            p0 = disreg.encode_patches(dc)
                        vel0 = torch.zeros_like(p0) if p_prev is None else (p0 - p_prev)
                        p_prev = p0
                        act_b = plan_goal_free_spoken_cem(world, energy_head, p0, vel0, k_cmd, mask)
                        for sa in act_b:
                            _, _, _, _, info = sim.step(sa.astype(np.float64))
                            xy_cur = _extract_object_xy(domain, info, sim)
                            if _quadrant_from_xy(xy_cur, mid) == target_q:
                                reached = True
                        cur_rgb = sim.render()
                        if reached:
                            break
                    hits += int(reached)
                    dist_red.append(d0 - float(np.linalg.norm(xy_cur - tgt_c)))
            finally:
                close_env(sim)
        sr = round(100.0 * hits / max(1, len(rows)), 2)
        dr = round(float(np.mean(dist_red)), 2)
        print(f"  [Spoken-H-Fiber {domain:8s} | {mode:24s}] reach_quad={sr:5.1f}% ({hits}/{len(rows)}) | mean_dist_closed={dr:+6.2f}", flush=True)
        return {"episodes": len(rows), "hits": hits, "reach_quad_pct": sr, "mean_dist_closed": dr}

    def _eval_tworoom_2stage_mission() -> dict:
        """2-Stage Continuous Goal-Image-Free Spoken Mission: reach Spoken Quad A -> then Spoken Quad B (crossing rooms!)."""
        with Archive("tworoom", root=a.data) as db:
            rows = goal_run.rows(db, "dev")[: min(32, a.n)]
            rng = np.random.default_rng(202688)
            sim = make_env("tworoom")
            mid = bounds["tworoom"]["mid"]
            leg1_ok, both_ok = 0, 0
            try:
                for idx_ep, row_i in enumerate(rows):
                    db.configure(sim, int(row_i), goal_run.OFFSET, goal_run.BASE + idx_ep)
                    xy0 = np.asarray(db._f["proprio"][int(row_i)][:2], dtype=np.float32)
                    q0 = _quadrant_from_xy(xy0, mid)
                    q1 = (q0 + 1) % 4
                    q2 = OPPOSITE_QUAD[q1]  # Cross-room second spoken target!
                    k1 = spoken_keys[q1][int(rng.integers(0, len(spoken_keys[q1])))]
                    k2 = spoken_keys[q2][int(rng.integers(0, len(spoken_keys[q2])))]

                    cur_rgb = sim.render()
                    p_prev = None
                    ok1, ok2 = False, False
                    for leg_q, leg_k in ((q1, k1), (q2, k2)):
                        hit_leg = False
                        for _ in range(9):
                            with torch.no_grad():
                                _, dc = ssl.encode_rgb_world(torch.from_numpy(np.ascontiguousarray(cur_rgb))[None])
                                p0 = disreg.encode_patches(dc)
                            vel0 = torch.zeros_like(p0) if p_prev is None else (p0 - p_prev)
                            p_prev = p0
                            for sa in plan_goal_free_spoken_cem(world, energy_head, p0, vel0, leg_k, mask):
                                _, _, _, _, info = sim.step(sa.astype(np.float64))
                                if _quadrant_from_xy(_extract_xy(info, sim), mid) == leg_q:
                                    hit_leg = True
                            cur_rgb = sim.render()
                            if hit_leg:
                                break
                        if leg_q == q1:
                            ok1 = hit_leg
                        else:
                            ok2 = hit_leg
                    leg1_ok += int(ok1)
                    both_ok += int(ok1 and ok2)
            finally:
                close_env(sim)
        r1 = round(100.0 * leg1_ok / max(1, len(rows)), 2)
        rb = round(100.0 * both_ok / max(1, len(rows)), 2)
        print(f"  [Spoken-H-Fiber TwoRoom 2-STAGE CONTINUOUS MISSION] Leg1={r1:5.1f}% | BOTH_LEGS={rb:5.1f}% ({both_ok}/{len(rows)})", flush=True)
        return {"episodes": len(rows), "leg1_pct": r1, "both_legs_pct": rb, "both_hits": both_ok}

    res = {
        "tworoom": {
            "zero_shot_raw_speech": _eval_domain("tworoom", "zero_shot_raw_speech", n_blocks=10),
            "zero_shot_real_human_speech": _eval_domain("tworoom", "zero_shot_real_human_speech", n_blocks=10) if human_keys else {},
            "text_oracle": _eval_domain("tworoom", "text_oracle", n_blocks=10),
            "opposite_speech_control": _eval_domain("tworoom", "opposite_speech_control", n_blocks=10),
            "continuous_2stage_spoken_mission": _eval_tworoom_2stage_mission(),
        },
        "pusht": {
            "zero_shot_raw_speech": _eval_domain("pusht", "zero_shot_raw_speech", n_blocks=10),
            "zero_shot_real_human_speech": _eval_domain("pusht", "zero_shot_real_human_speech", n_blocks=10) if human_keys else {},
            "text_oracle": _eval_domain("pusht", "text_oracle", n_blocks=10),
            "opposite_speech_control": _eval_domain("pusht", "opposite_speech_control", n_blocks=10),
        },
    }

    a.out_head.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.detach().cpu() for k, v in energy_head.state_dict().items()}}, a.out_head)
    report = {
        "experiment": "omni_v10_spoken_hfiber_goal_image_free",
        "base_ckpt": a.ckpt.name,
        "base_sha256": bundle.info["sha256"],
        "zero_whisper": True,
        "zero_clip": True,
        "zero_goal_image_at_test": True,
        "zero_audio_in_sim_training": True,
        "train_info": train_info,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "results": res,
    }
    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    h = hashlib.sha256(a.out_report.read_bytes()).hexdigest()[:16]
    print(f"\n=== SPOKEN-H-FIBER COMPLETE ({report['elapsed_sec']}s, sha={h}) -> {a.out_report} ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--bridge", type=Path, default=Path("models/multimodal/universal_a2t_bridge.npz"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--espeak-root", type=Path, default=Path("scratch/espeak/usr"))
    p.add_argument("--speech-npz", type=Path, default=Path("scratch/sc_dir_test_wavs.npz"))
    p.add_argument("--out-head", type=Path, default=Path("models/multimodal/fiber_v10_spoken_energy.pt"))
    p.add_argument("--out-report", type=Path, default=Path("results/multimodal/omni_v10/v10_spoken_hfiber.json"))
    p.add_argument("--n-train-per-dom", type=int, default=3500)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
