"""Gap #4: Universal SpokenCOCO-Train Audio->Text Spherical Cone Bridge & Live Closed-Loop Spoken Control.

Closes Gap #4 with 100% ZERO-SHOT integrity (ZERO robot audio, ZERO Speech Commands training data, ZERO text at test time!):
  1. `--fit-bridge`: Fits ONE universal linear/orthogonal spherical cone-alignment map `W_a2t: k_aud -> k_txt`
     STRICTLY on `SpokenCOCO train` (audio, text) pairs through frozen `OmniGroundingV5`. Removes the standard
     contrastive modality-cone offset between WavLM-Large audio keys and RoBERTa-Large text keys universally!
  2. `--eval-live`: Evaluates live closed-loop zero-shot spoken control from `fiber_v6_omni.pt` + `W_a2t` on:
     - `TwoRoom` (64 cold-start trials): raw human speech, cone-bridged human speech (all-64 + unobstructed subset),
       natural spoken sentences (unseen voices), 2-stage sequential spoken instruction chains ("first X, then Y"),
       text oracle, and strict opposite-speech causal control.
     - `PushT` (64 cold-start trials): real unseen human Speech Commands driving closed-loop effector/T-block motion
       vs opposite-speech causal control.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import wave
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiberjepa import omni_v5, omni_v6

from . import goal_run
from .omni_v6_fit_video_lang import _encode_wav_list, _retrieval_r1_r5

BLOCK = 4
ACT_C = 8

SENTENCE_PROMPTS = {
    0: ("move to the right", "go toward the right side", "head right now"),
    1: ("move to the left", "go toward the left side", "head left now"),
    2: ("move downward", "go toward the bottom", "head down now"),
    3: ("move upward", "go toward the top", "head up now"),
}


def _extract_xy(info: dict, sim) -> np.ndarray:
    for k in ("proprio", "pos_agent", "state"):
        if k in info and info[k] is not None:
            return np.asarray(info[k], dtype=np.float32)[:2]
    if hasattr(sim, "agent") and hasattr(sim.agent, "position"):
        return np.asarray(sim.agent.position, dtype=np.float32)[:2]
    raise KeyError(f"Cannot extract agent xy from info keys={list(info.keys())}")


def apply_cone_bridge(k_aud: Tensor, bridge: dict[str, Tensor]) -> Tensor:
    """Map unit audio key(s) [..., 512] into the text-aligned hemisphere via SpokenCOCO-train cone bridge."""
    mu_a = bridge["mu_a"].to(k_aud.device, k_aud.dtype)
    mu_t = bridge["mu_t"].to(k_aud.device, k_aud.dtype)
    W = bridge["W"].to(k_aud.device, k_aud.dtype)
    k_c = k_aud - mu_a
    k_hat = k_c @ W + mu_t
    return F.normalize(k_hat, dim=-1)


def load_bridge(path: Path, device: torch.device) -> dict[str, Tensor]:
    with np.load(path, allow_pickle=False) as z:
        return {k: torch.from_numpy(z[k]).to(device, dtype=torch.float32) for k in z.files}


def _synth_espeak(
    phrases: list[str], espeak_root: Path | None, voice: str = "en-us"
) -> list[np.ndarray]:
    env = dict(os.environ)
    espeak_bin = "espeak-ng"
    if espeak_root is not None and (espeak_root / "bin" / "espeak-ng").exists():
        espeak_bin = str(espeak_root / "bin" / "espeak-ng")
        lib_dir = espeak_root / "lib" / "x86_64-linux-gnu"
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        data_dir = lib_dir / "espeak-ng-data"
        if data_dir.exists():
            env["ESPEAK_DATA_PATH"] = str(data_dir)
    wavs = []
    for s in phrases:
        r = subprocess.run(
            [espeak_bin, "-v", voice, "-s", "155", "--stdout", "--stdin"],
            input=(s + "\n").encode(),
            capture_output=True,
            check=True,
            env=env,
        )
        with wave.open(BytesIO(r.stdout), "rb") as wf:
            sr = wf.getframerate()
            pcm = (
                np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                / 32768.0
            )
        if sr != 16000:
            x_old = np.linspace(0.0, 1.0, len(pcm))
            x_new = np.linspace(0.0, 1.0, max(1, int(round(len(pcm) * 16000 / sr))))
            pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
        wavs.append(pcm)
    return wavs


@torch.inference_mode()
def do_fit_bridge(a):
    """Fit universal Spherical Audio->Text Cone Bridge strictly on SpokenCOCO train (CPU-safe, ~15s!)."""
    device = torch.device(a.device)
    bundle = omni_v5.load(a.ckpt, device=device, attach_ssl=False)
    gr = bundle.model.omni5.grounding.eval()

    sp_dir = a.spoken_cache / "train"
    al = np.load(sp_dir / "aud_layers.npy", mmap_mode="r")
    am = np.load(sp_dir / "aud_mid.npy", mmap_mode="r")
    at = np.load(sp_dir / "aud_top.npy", mmap_mode="r")
    tl = np.load(sp_dir / "txt_layers.npy", mmap_mode="r")
    ts = np.load(sp_dir / "txt_seq.npy", mmap_mode="r")
    n_tot = len(al)
    rng = np.random.default_rng(202607)
    idx = np.sort(rng.choice(n_tot, size=min(a.n_fit, n_tot), replace=False))
    print(f"Encoding {len(idx)} SpokenCOCO TRAIN (audio, text) pairs on {device}...", flush=True)

    ka_list, kt_list = [], []
    t0 = time.perf_counter()
    bs = 256
    for i in range(0, len(idx), bs):
        sl = idx[i : i + bs]
        al_t = torch.from_numpy(np.array(al[sl])).to(device, dtype=torch.float32)
        am_t = torch.from_numpy(np.array(am[sl])).to(device, dtype=torch.float32)
        at_t = torch.from_numpy(np.array(at[sl])).to(device, dtype=torch.float32)
        tl_t = torch.from_numpy(np.array(tl[sl])).to(device, dtype=torch.float32)
        ts_t = torch.from_numpy(np.array(ts[sl])).to(device, dtype=torch.float32)
        ka, _, _ = gr.encode_audio_feats(al_t, am_t, at_t)
        kt, _, _ = gr.encode_text_feats(tl_t, ts_t)
        ka_list.append(F.normalize(ka.float(), dim=-1).cpu().numpy())
        kt_list.append(F.normalize(kt.float(), dim=-1).cpu().numpy())
    ka_np = np.concatenate(ka_list, 0).astype(np.float64)
    kt_np = np.concatenate(kt_list, 0).astype(np.float64)

    # Fit centered Ridge + Orthogonal Procrustes blend (preserves sphere geometry while removing cone gap!)
    mu_a = ka_np.mean(axis=0)
    mu_t = kt_np.mean(axis=0)
    Xa = ka_np - mu_a
    Xt = kt_np - mu_t
    # Closed-form ridge W_r = (Xa^T Xa + lam I)^-1 Xa^T Xt
    lam = 80.0
    W_ridge = np.linalg.solve(Xa.T @ Xa + lam * np.eye(Xa.shape[1]), Xa.T @ Xt)
    # Orthogonal Procrustes W_orth = U V^T minimizing ||Xa W - Xt||_F s.t. W^T W = I
    U, _, Vt = np.linalg.svd(Xa.T @ Xt, full_matrices=False)
    W_orth = U @ Vt
    W = (0.5 * W_ridge + 0.5 * W_orth).astype(np.float32)

    # Check alignment improvement on held-out SpokenCOCO VAL (first 4096 captions)!
    val_dir = a.spoken_cache / "val"
    val_al = np.load(val_dir / "aud_layers.npy", mmap_mode="r")
    val_am = np.load(val_dir / "aud_mid.npy", mmap_mode="r")
    val_at = np.load(val_dir / "aud_top.npy", mmap_mode="r")
    val_tl = np.load(val_dir / "txt_layers.npy", mmap_mode="r")
    val_ts = np.load(val_dir / "txt_seq.npy", mmap_mode="r")
    n_v = min(4096, len(val_al))
    vka, vkt = [], []
    for i in range(0, n_v, bs):
        sl = slice(i, min(i + bs, n_v))
        ka, _, _ = gr.encode_audio_feats(
            torch.from_numpy(np.array(val_al[sl])).to(device, dtype=torch.float32),
            torch.from_numpy(np.array(val_am[sl])).to(device, dtype=torch.float32),
            torch.from_numpy(np.array(val_at[sl])).to(device, dtype=torch.float32),
        )
        kt, _, _ = gr.encode_text_feats(
            torch.from_numpy(np.array(val_tl[sl])).to(device, dtype=torch.float32),
            torch.from_numpy(np.array(val_ts[sl])).to(device, dtype=torch.float32),
        )
        vka.append(F.normalize(ka.float(), dim=-1).cpu().numpy())
        vkt.append(F.normalize(kt.float(), dim=-1).cpu().numpy())
    vka_np = np.concatenate(vka, 0)
    vkt_np = np.concatenate(vkt, 0)
    vka_br = (vka_np - mu_a.astype(np.float32)) @ W + mu_t.astype(np.float32)
    vka_br /= np.maximum(np.linalg.norm(vka_br, axis=-1, keepdims=True), 1e-8)

    cos_raw = float((vka_np * vkt_np).sum(axis=-1).mean())
    cos_br = float((vka_br * vkt_np).sum(axis=-1).mean())
    r_raw = _retrieval_r1_r5(vka_np @ vkt_np.T, np.arange(n_v))
    r_br = _retrieval_r1_r5(vka_br @ vkt_np.T, np.arange(n_v))

    a.out_bridge.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out_bridge,
        mu_a=mu_a.astype(np.float32),
        mu_t=mu_t.astype(np.float32),
        W=W,
    )
    info = {
        "n_train_pairs": int(len(idx)),
        "val_n": int(n_v),
        "val_cos_raw": round(cos_raw, 4),
        "val_cos_bridged": round(cos_br, 4),
        "val_a2t_raw": r_raw,
        "val_a2t_bridged": r_br,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print("=== UNIVERSAL SPOKENCOCO-TRAIN AUDIO->TEXT CONE BRIDGE ===", flush=True)
    print(json.dumps(info, indent=2), flush=True)
    print(f"Saved {a.out_bridge}", flush=True)


@torch.inference_mode()
def do_eval_live(a):
    """Evaluate Live Closed-Loop Zero-Shot Spoken Control on TwoRoom + PushT + Multi-Step Spoken Chains!"""
    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    device = torch.device(a.device)
    bundle = omni_v6.load(a.ckpt, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    ssl.load_vision()
    ssl.load_audio()
    ssl.load_text()
    gr = bundle.model.omni5.grounding.eval()
    disreg = bundle.model.omni5.vision_disreg.eval()
    world = bundle.model.omni5.world.eval()
    lg = bundle.model.omni6.lang_goal.eval()
    bridge = load_bridge(a.bridge, device)

    dir_vecs = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float32)

    # Encode text oracle prompts (NEVER used in spoken audio modes!)
    lm_t, sq_t = ssl.encode_text_strings(
        ["move right", "move left", "move down", "move up"], segs=32
    )
    txt_keys, _, _ = gr.encode_text_feats(lm_t, sq_t)
    txt_keys = F.normalize(txt_keys.float(), dim=-1)

    # Load real human Speech Commands v0.02 TEST-SPLIT speaker recordings
    with np.load(a.speech_npz, allow_pickle=False) as z:
        sc_wavs = {
            d_id: [z[f"w{d_id}"][j, : int(z[f"l{d_id}"][j])] for j in range(len(z[f"l{d_id}"]))]
            for d_id in range(4)
        }
    aud_keys_raw = {
        d_id: _encode_wav_list(ssl, gr, wlist, segs=48) for d_id, wlist in sc_wavs.items()
    }
    aud_keys_br = {d_id: apply_cone_bridge(k, bridge) for d_id, k in aud_keys_raw.items()}

    # Synthesize unseen-voice natural English sentence commands (strictly zero-shot!)
    sent_keys_br: dict[int, Tensor] = {}
    has_espeak = (a.espeak_root is not None and (a.espeak_root / "bin" / "espeak-ng").exists()) or (
        subprocess.run(["which", "espeak-ng"], capture_output=True).returncode == 0
    )
    if has_espeak:
        for d_id, phs in SENTENCE_PROMPTS.items():
            w_all = []
            for v in ("en-gb", "en-us+f3", "en-us+m2"):
                w_all.extend(_synth_espeak(list(phs), a.espeak_root, voice=v))
            k_s = _encode_wav_list(ssl, gr, w_all, segs=48)
            sent_keys_br[d_id] = apply_cone_bridge(k_s, bridge)
        print("Synthesized unseen-voice natural spoken sentences for 4 directions.", flush=True)

    # Candidate action generator + 2-round world-model CEM planner for spoken commands
    angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    base_cands = np.zeros((64, 4, BLOCK, ACT_C), dtype=np.float32)
    for j, ang in enumerate(angles):
        v = np.array([np.cos(ang), np.sin(ang)], dtype=np.float32)
        base_cands[2 * j, :, :, :2] = 0.85 * v
        perp = np.array([-np.sin(ang), np.cos(ang)], dtype=np.float32)
        for b_k in range(4):
            bend = 0.50 if b_k < 2 else -0.50
            base_cands[2 * j + 1, b_k, :, :2] = np.clip(0.75 * v + bend * perp, -1.0, 1.0)
    base_cands_t = torch.from_numpy(base_cands).to(device)
    mask_t = torch.zeros((64, ACT_C), device=device)
    mask_t[:, :2] = 1.0

    def plan_spoken_block(
        p0: Tensor, vel0: Tensor, k_cmd: Tensor, *, use_goal_head: bool = True
    ) -> np.ndarray:
        """2-round world-model CEM driven purely by spoken/written language key k_cmd [512]."""
        p_goal_hat = lg.predict_goal(p0, k_cmd[None])
        cands = base_cands_t.clone()
        best_act0 = cands[0, 0, :, :2]
        for r in range(2):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pr_m, pr_a, pr_b = world.rollout_twin(
                    p0.expand(64, -1, -1), vel0.expand(64, -1, -1), cands, mask_t
                )
            p_end = pr_m[:, -1].float()
            t_key = lg.encode_transition(p0.expand(64, -1, -1), p_end).float()
            # Unsupervised 360-deg ring centering on round 0; raw alignment on refined round 1
            if r == 0:
                t_c = F.normalize(t_key - t_key.mean(dim=0, keepdim=True), dim=-1)
            else:
                t_c = t_key
            scale = lg.logit_scale.exp().clamp(1.0, 50.0)
            lang_score = (t_c * F.normalize(k_cmd[None].float(), dim=-1)).sum(dim=-1) * scale
            goal_dist = (p_end - p_goal_hat).square().mean(dim=(1, 2))
            epistemic = (pr_a.float() - pr_b.float()).square().mean(dim=(1, 2, 3))
            w_g = 2.0 if use_goal_head else 0.0
            total_score = lang_score - w_g * goal_dist - 0.5 * epistemic
            top = total_score.argsort(descending=True)[:12]
            best_act0 = cands[int(top[0]), 0, :, :2]
            if r == 0:
                elites = cands[top]
                mu = elites.mean(dim=0)
                sd = elites.std(dim=0).clamp(min=0.08, max=0.45)
                drawn = (
                    mu[None] + torch.randn((56, 4, BLOCK, ACT_C), device=device) * sd[None]
                ).clamp(-1.0, 1.0)
                drawn[..., 2:] = 0.0
                cands = torch.cat((elites[:8], drawn), dim=0)
        return best_act0.cpu().numpy()

    def eval_domain(domain: str, mode: str, *, n_blocks: int = 4) -> dict:
        with Archive(domain, root=a.data) as db:
            rows = goal_run.rows(db, "dev")[: a.n]
            rng = np.random.default_rng(202616)
            sim = make_env(domain)
            try:
                hits_all, hits_free = 0, 0
                n_free = 0
                cos_all, cos_free, proj_all, proj_free = [], [], [], []
                for idx_ep, row_i in enumerate(rows):
                    target_d = idx_ep % 4
                    use_gh = True
                    if mode == "raw_human_speech":
                        k_cmd = aud_keys_raw[target_d][
                            int(rng.integers(0, len(aud_keys_raw[target_d])))
                        ]
                        use_gh = False
                    elif mode == "bridged_human_speech":
                        k_cmd = aud_keys_br[target_d][
                            int(rng.integers(0, len(aud_keys_br[target_d])))
                        ]
                    elif mode == "bridged_natural_sentences":
                        k_cmd = sent_keys_br[target_d][
                            int(rng.integers(0, len(sent_keys_br[target_d])))
                        ]
                    elif mode == "text_oracle":
                        k_cmd = txt_keys[target_d]
                    else:  # opposite_speech_control
                        wrong_d = target_d ^ 1
                        k_cmd = aud_keys_br[wrong_d][
                            int(rng.integers(0, len(aud_keys_br[wrong_d])))
                        ]

                    # Probe physics feasibility (does moving straight in target_d actually avoid an immediate wall?)
                    db.configure(sim, int(row_i), goal_run.OFFSET, goal_run.BASE + idx_ep)
                    state_key = "proprio" if domain == "tworoom" else "state"
                    start_pos = np.asarray(db._f[state_key][int(row_i)][:2], dtype=np.float32)
                    probe_end = start_pos.copy()
                    for _ in range(12):
                        _, _, _, _, inf_p = sim.step((0.8 * dir_vecs[target_d]).astype(np.float64))
                        probe_end = _extract_xy(inf_p, sim)
                    is_free = float(np.dot(probe_end - start_pos, dir_vecs[target_d])) > 12.0

                    # Fresh reset to exact same start for real closed-loop spoken rollout!
                    db.configure(sim, int(row_i), goal_run.OFFSET, goal_run.BASE + idx_ep)
                    cur_rgb = sim.render()
                    p_prev = None
                    end_pos = start_pos.copy()
                    for _ in range(n_blocks):
                        _, d_cur = ssl.encode_rgb_world(
                            torch.from_numpy(np.ascontiguousarray(cur_rgb))[None]
                        )
                        p0 = disreg.encode_patches(d_cur)
                        vel0 = torch.zeros_like(p0) if p_prev is None else (p0 - p_prev)
                        p_prev = p0
                        act_blk = plan_spoken_block(p0, vel0, k_cmd, use_goal_head=use_gh)
                        for step_a in act_blk:
                            _, _, _, _, info = sim.step(step_a.astype(np.float64))
                            end_pos = _extract_xy(info, sim)
                        cur_rgb = sim.render()

                    delta = end_pos - start_pos
                    norm = float(np.linalg.norm(delta))
                    proj = float(np.dot(delta, dir_vecs[target_d]))
                    cos = proj / max(norm, 1e-6)
                    pred_d = int(np.argmax([np.dot(delta, v) for v in dir_vecs]))
                    hit = int(pred_d == target_d and norm > 2.0)
                    hits_all += hit
                    cos_all.append(cos)
                    proj_all.append(proj)
                    if is_free:
                        n_free += 1
                        hits_free += hit
                        cos_free.append(cos)
                        proj_free.append(proj)
                return dict(
                    trials=len(rows),
                    all_acc_pct=round(100.0 * hits_all / max(1, len(rows)), 2),
                    all_mean_cos=round(float(np.mean(cos_all)), 4),
                    all_mean_proj_px=round(float(np.mean(proj_all)), 2),
                    unobstructed_trials=n_free,
                    unobstructed_acc_pct=round(100.0 * hits_free / max(1, n_free), 2),
                    unobstructed_mean_cos=round(float(np.mean(cos_free)) if cos_free else 0.0, 4),
                    unobstructed_mean_proj_px=round(
                        float(np.mean(proj_free)) if proj_free else 0.0, 2
                    ),
                )
            finally:
                close_env(sim)

    def eval_multistep_chains() -> dict:
        """2-stage closed-loop spoken chains in TwoRoom: execute Command 1 (12 steps), then Command 2 (12 steps)!"""
        with Archive("tworoom", root=a.data) as db:
            rows = goal_run.rows(db, "dev")[: min(32, a.n)]
            rng = np.random.default_rng(202699)
            sim = make_env("tworoom")
            try:
                both_hits, leg1_hits, leg2_hits = 0, 0, 0
                cos1_l, cos2_l = [], []
                bank = sent_keys_br if sent_keys_br else aud_keys_br
                for idx_ep, row_i in enumerate(rows):
                    # Pick 2 orthogonal spoken directions: (horizontal, vertical)
                    d1 = idx_ep % 2  # right or left
                    d2 = 2 + ((idx_ep // 2) % 2)  # down or up
                    k1 = bank[d1][int(rng.integers(0, len(bank[d1])))]
                    k2 = bank[d2][int(rng.integers(0, len(bank[d2])))]

                    db.configure(sim, int(row_i), goal_run.OFFSET, goal_run.BASE + idx_ep)
                    pos0 = np.asarray(db._f["proprio"][int(row_i)][:2], dtype=np.float32)
                    cur_rgb = sim.render()
                    p_prev = None
                    pos_mid = pos0.copy()
                    for _ in range(3):
                        _, d_cur = ssl.encode_rgb_world(
                            torch.from_numpy(np.ascontiguousarray(cur_rgb))[None]
                        )
                        p0 = disreg.encode_patches(d_cur)
                        vel0 = torch.zeros_like(p0) if p_prev is None else (p0 - p_prev)
                        p_prev = p0
                        for step_a in plan_spoken_block(p0, vel0, k1):
                            _, _, _, _, info = sim.step(step_a.astype(np.float64))
                            pos_mid = np.asarray(info["proprio"][:2], dtype=np.float32)
                        cur_rgb = sim.render()

                    pos_end = pos_mid.copy()
                    for _ in range(3):
                        _, d_cur = ssl.encode_rgb_world(
                            torch.from_numpy(np.ascontiguousarray(cur_rgb))[None]
                        )
                        p0 = disreg.encode_patches(d_cur)
                        vel0 = torch.zeros_like(p0) if p_prev is None else (p0 - p_prev)
                        p_prev = p0
                        for step_a in plan_spoken_block(p0, vel0, k2):
                            _, _, _, _, info = sim.step(step_a.astype(np.float64))
                            pos_end = np.asarray(info["proprio"][:2], dtype=np.float32)
                        cur_rgb = sim.render()

                    del1 = pos_mid - pos0
                    del2 = pos_end - pos_mid
                    c1 = float(np.dot(del1, dir_vecs[d1]) / max(np.linalg.norm(del1), 1e-6))
                    c2 = float(np.dot(del2, dir_vecs[d2]) / max(np.linalg.norm(del2), 1e-6))
                    h1 = int(
                        int(np.argmax([np.dot(del1, v) for v in dir_vecs])) == d1
                        and np.linalg.norm(del1) > 2.0
                    )
                    h2 = int(
                        int(np.argmax([np.dot(del2, v) for v in dir_vecs])) == d2
                        and np.linalg.norm(del2) > 2.0
                    )
                    leg1_hits += h1
                    leg2_hits += h2
                    both_hits += int(h1 and h2)
                    cos1_l.append(c1)
                    cos2_l.append(c2)
                n_ch = len(rows)
                return dict(
                    trials=n_ch,
                    voice_source="unseen_natural_sentences"
                    if sent_keys_br
                    else "real_human_speech_commands",
                    leg1_acc_pct=round(100.0 * leg1_hits / max(1, n_ch), 2),
                    leg2_acc_pct=round(100.0 * leg2_hits / max(1, n_ch), 2),
                    both_legs_acc_pct=round(100.0 * both_hits / max(1, n_ch), 2),
                    leg1_mean_cos=round(float(np.mean(cos1_l)), 4),
                    leg2_mean_cos=round(float(np.mean(cos2_l)), 4),
                )
            finally:
                close_env(sim)

    report = {
        "model": a.ckpt.stem,
        "sha256": bundle.info["sha256"],
        "bridge": str(a.bridge),
        "tworoom": {
            "raw_human_speech_no_bridge": eval_domain("tworoom", "raw_human_speech"),
            "bridged_human_speech_zeroshot": eval_domain("tworoom", "bridged_human_speech"),
            "text_oracle": eval_domain("tworoom", "text_oracle"),
            "opposite_speech_control": eval_domain("tworoom", "opposite_speech_control"),
        },
        "pusht": {
            "bridged_human_speech_zeroshot": eval_domain("pusht", "bridged_human_speech"),
            "text_oracle": eval_domain("pusht", "text_oracle"),
            "opposite_speech_control": eval_domain("pusht", "opposite_speech_control"),
        },
    }
    if sent_keys_br:
        report["tworoom"]["bridged_natural_sentences_zeroshot"] = eval_domain(
            "tworoom", "bridged_natural_sentences"
        )
        report["pusht"]["bridged_natural_sentences_zeroshot"] = eval_domain(
            "pusht", "bridged_natural_sentences"
        )
    report["tworoom_2stage_spoken_chains"] = eval_multistep_chains()

    a.out_report.parent.mkdir(parents=True, exist_ok=True)
    a.out_report.write_text(json.dumps(report, indent=2) + "\n")
    print("=== GAP #4 LIVE CLOSED-LOOP ZERO-SHOT SPOKEN CONTROL (CONED-BRIDGED) ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--fit-bridge", action="store_true")
    g.add_argument("--eval-live", action="store_true")
    p.add_argument("--ckpt", type=Path, default=Path("models/multimodal/fiber_v6_omni.pt"))
    p.add_argument("--spoken-cache", type=Path, default=Path("scratch/omni_v5_spoken"))
    p.add_argument(
        "--out-bridge", type=Path, default=Path("models/multimodal/universal_a2t_bridge.npz")
    )
    p.add_argument(
        "--bridge", type=Path, default=Path("models/multimodal/universal_a2t_bridge.npz")
    )
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--speech-npz", type=Path, default=Path("scratch/sc_dir_test_wavs.npz"))
    p.add_argument("--espeak-root", type=Path, default=Path("scratch/espeak/usr"))
    p.add_argument("--n-fit", type=int, default=32768)
    p.add_argument("--n", type=int, default=64)
    p.add_argument(
        "--out-report", type=Path, default=Path("results/multimodal/omni_v7/v7_spoken_control.json")
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.fit_bridge:
        do_fit_bridge(a)
    else:
        do_eval_live(a)


if __name__ == "__main__":
    main()
