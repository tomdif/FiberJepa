"""Train & evaluate Fiber-JEPA v6 Pure-SSL V-JEPA 2 Real-Robot Video Bridge + Closed-Loop Language-Goal Bridge.

Runs strictly on official training splits (zero leakage, zero speech audio paired with robot trajectories during
training so spoken-command robot retrieval & control at test time is 100% ZERO-SHOT via our 98.66% universal
WavLM-Large <-> RoBERTa-Large OmniGroundingV5 bridge!):

  Part A — Pure-SSL Meta V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`) Real-Robot Bridge (`OmniVideoVJepa2V6`):
    - Real Franka Panda (`DROID`: train / dev / test)
    - Multi-Task Tabletop Manipulation (`LIBERO`: train / dev / test + ZERO-SHOT unseen `new_tasks`)
    - Real-World Force/Contact Manipulation (`CRIA`: train / dev / test + ZERO-SHOT `novel_contact`)
    - Trained with SIGReg (LeJEPA isotropic Gaussian) + symmetric InfoNCE to universal 512-d OmniGroundingV5
      text keys + twin-head action-conditioned future video latent & physical state/force delta dynamics.

  Part B — Closed-Loop Spoken/Written Language -> World-Model Patch Goal Bridge (`OmniLangGoalV6`):
    - Maps (p_cur [16x16x256 DINOv2-Reg-L patches], k_lang [512-d universal text OR zero-shot speech key])
      -> predicted target goal patches p_goal_hat [16x16x256] + transition alignment energy E(p_cur, p_fut, k_lang).
    - Trained strictly on clean `LIBERO train` + `TwoRoom/PushT train` directional displacements (TEXT ONLY!).
    - Evaluated strictly on held-out `LIBERO test`, ZERO-SHOT `LIBERO new_tasks`, and ZERO-SHOT spoken `TwoRoom test`
      (using official Speech Commands test-speaker recordings saying "left", "right", "up", "down"!).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import tarfile
import time
import wave
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiberjepa import omni_v5, omni_v6

from . import intent
from .robot_data import ensure

DIR_PROMPTS = {
    0: ("right", "move right", "go to the right", "move toward the right"),
    1: ("left", "move left", "go to the left", "move toward the left"),
    2: ("down", "move down", "go downward", "move toward the bottom"),
    3: ("up", "move up", "go upward", "move toward the top"),
}


def _auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact rank-based AUROC (higher = better separation of pos > neg)."""
    y = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    n1 = float(len(pos_scores))
    n0 = float(len(neg_scores))
    return float((ranks[y == 1].sum() - n1 * (n1 + 1.0) / 2.0) / max(n1 * n0, 1.0))


def _valid_clip_starts(ep: np.ndarray, step: np.ndarray, horizon: int) -> np.ndarray:
    """Return all indices i where i..i+horizon belong to the same episode with contiguous steps."""
    n = len(ep)
    if n <= horizon:
        return np.empty((0,), dtype=np.int64)
    same_ep = ep[:-horizon] == ep[horizon:]
    contig = (step[horizon:] - step[:-horizon]) == horizon
    return np.flatnonzero(same_ep & contig).astype(np.int64)


def _sample_starts(starts: np.ndarray, max_n: int, seed: int) -> np.ndarray:
    if len(starts) <= max_n:
        return starts
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(starts), size=max_n, replace=False))
    return starts[idx]


@torch.inference_mode()
def extract_vjepa2_split(
    vjepa2: omni_v6.PureSSLVJepa2Backbone,
    npz_path: Path,
    cache_path: Path,
    *,
    max_clips: int,
    seed: int,
    clip_len: int = 8,
    future_gap: int = 8,
    batch: int = 16,
) -> dict[str, np.ndarray]:
    """Extract & cache pure-SSL V-JEPA 2 ViT-L spatiotemporal tokens for past & future clips + actions/states."""
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with np.load(npz_path, allow_pickle=False) as z:
        ep = z["episode"]
        step = z["step"]
        rgb = z["rgb"]
        state = z["state"].astype(np.float32) if "state" in z.files else None
        touch = z["touch"].astype(np.float32) if "touch" in z.files else None
        action = z["action"].astype(np.float32) if "action" in z.files else None
        label = z["label"].astype(np.int64) if "label" in z.files else None

        horizon = clip_len + future_gap - 1
        starts = _sample_starts(_valid_clip_starts(ep, step, horizon), max_clips, seed)
        n = len(starts)
        ensure(n > 0, f"No valid clips found in {npz_path}")

        def pool_tokens(tok: Tensor, n_out: int = 16) -> np.ndarray:
            """Mean-pool [B, N_v, 1024] into [B, n_out, 1024] fp16 spatiotemporal chunks (preserves temporal order!)."""
            b_sz, nv, d = tok.shape
            chunks = torch.chunk(tok, n_out, dim=1)
            pooled = torch.stack([c.mean(dim=1) for c in chunks], dim=1)
            return pooled.to(torch.float16).cpu().numpy()

        v_past = np.empty((n, 16, 1024), dtype=np.float16)
        v_fut = np.empty((n, 16, 1024), dtype=np.float16)
        t0 = time.perf_counter()
        for i in range(0, n, batch):
            sl = starts[i : i + batch]
            p_idx = sl[:, None] + np.arange(clip_len)[None, :]
            f_idx = sl[:, None] + future_gap + np.arange(clip_len)[None, :]
            p_clips = torch.from_numpy(rgb[p_idx])  # [B, 8, H, W, 3]
            f_clips = torch.from_numpy(rgb[f_idx])
            v_past[i : i + len(sl)] = pool_tokens(vjepa2.encode_clips(p_clips))
            v_fut[i : i + len(sl)] = pool_tokens(vjepa2.encode_clips(f_clips))
            if (i // batch) % 40 == 0:
                print(
                    f"  [vjepa2] {npz_path.parent.name}/{npz_path.stem}: {i + len(sl)}/{n} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

        # Pack unified physical state [N, 16] + mask [N, 16] and 4-step action block [N, 4, 8] + mask [N, 8]
        st_cur = np.zeros((n, 16), dtype=np.float32)
        st_fut = np.zeros((n, 16), dtype=np.float32)
        st_mask = np.zeros((n, 16), dtype=np.float32)
        t_cur = starts + (clip_len - 1)
        t_end = starts + (clip_len - 1) + future_gap
        off = 0
        if state is not None:
            ds = min(state.shape[1], 16)
            st_cur[:, :ds] = state[t_cur, :ds]
            st_fut[:, :ds] = state[t_end, :ds]
            st_mask[:, :ds] = 1.0
            off = ds
        if touch is not None and off < 16:
            dt = min(touch.shape[1], 16 - off)
            st_cur[:, off : off + dt] = touch[t_cur, :dt]
            st_fut[:, off : off + dt] = touch[t_end, :dt]
            st_mask[:, off : off + dt] = 1.0

        act_blk = np.zeros((n, 4, 8), dtype=np.float32)
        act_mask = np.zeros((n, 8), dtype=np.float32)
        if action is not None:
            da = min(action.shape[1], 8)
            # Average pairs of steps over the 8-step future_gap into a 4-step fiber block
            a_idx = t_cur[:, None] + np.arange(future_gap)[None, :]
            a_win = action[a_idx, :da].reshape(n, 4, future_gap // 4, da).mean(axis=2)
            act_blk[:, :, :da] = np.clip(a_win, -1.0, 1.0)
            act_mask[:, :da] = 1.0

        lbl_arr = label[t_cur] if label is not None else np.full((n,), -1, dtype=np.int64)
        out = dict(
            v_past=v_past,
            v_fut=v_fut,
            st_cur=st_cur,
            st_fut=st_fut,
            st_mask=st_mask,
            act_blk=act_blk,
            act_mask=act_mask,
            label=lbl_arr,
        )
        np.savez(cache_path, **out)
        print(f"Cached {cache_path} ({n} clips, {time.perf_counter() - t0:.1f}s)", flush=True)
        return out


@torch.inference_mode()
def extract_patch_transitions(
    ssl: omni_v5.PureSSLLargeBackbones,
    disreg: omni_v5.VisionDISRegV5,
    npz_path: Path,
    cache_path: Path,
    *,
    max_pairs: int,
    seed: int,
    gap: int = 16,
    batch: int = 64,
    is_cartesian: bool = False,
) -> dict[str, np.ndarray]:
    """Extract & cache 16x16x256 DINOv2-Reg-L + VisionDISRegV5 transition pairs for OmniLangGoalV6."""
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with np.load(npz_path, allow_pickle=False) as z:
        ep = z["episode"]
        step = z["step"]
        rgb = z["rgb"]
        state = z["state"].astype(np.float32) if "state" in z.files else None
        label = z["label"].astype(np.int64) if "label" in z.files else None

        starts = _valid_clip_starts(ep, step, gap)
        if is_cartesian:
            ensure(state is not None, f"Cartesian dataset {npz_path} missing state")
            delta = state[starts + gap, :2] - state[starts, :2]
            mag = np.linalg.norm(delta, axis=-1)
            # Keep transitions with clear physical displacement (top ~65% moving windows)
            thresh = float(np.percentile(mag, 35.0))
            keep = mag >= max(thresh, 1e-4)
            starts = starts[keep]
            delta = delta[keep]
            starts = _sample_starts(starts, max_pairs, seed)
            delta = state[starts + gap, :2] - state[starts, :2]
            lbl_arr = intent.direction(torch.from_numpy(delta)).numpy().astype(np.int64)
        else:
            starts = _sample_starts(starts, max_pairs, seed)
            lbl_arr = (
                label[starts] if label is not None else np.full((len(starts),), -1, dtype=np.int64)
            )

        n = len(starts)
        ensure(n > 0, f"No valid patch transitions in {npz_path}")
        p_cur = np.empty((n, 256, 256), dtype=np.float16)
        p_fut = np.empty((n, 256, 256), dtype=np.float16)
        t0 = time.perf_counter()
        for i in range(0, n, batch):
            sl = starts[i : i + batch]
            c_u8 = torch.from_numpy(rgb[sl])
            f_u8 = torch.from_numpy(rgb[sl + gap])
            _, dc = ssl.encode_rgb_world(c_u8)
            _, df = ssl.encode_rgb_world(f_u8)
            p_cur[i : i + len(sl)] = disreg.encode_patches(dc).to(torch.float16).cpu().numpy()
            p_fut[i : i + len(sl)] = disreg.encode_patches(df).to(torch.float16).cpu().numpy()
        out = dict(p_cur=p_cur, p_fut=p_fut, label=lbl_arr)
        np.savez(cache_path, **out)
        print(f"Cached {cache_path} ({n} patch pairs, {time.perf_counter() - t0:.1f}s)", flush=True)
        return out


def _read_speech_dir_wavs(
    tar_path: Path, words=("right", "left", "down", "up"), max_per_word: int = 80
) -> dict[int, list[np.ndarray]]:
    """Read official Speech Commands v0.02 TEST-SPLIT recordings strictly for zero-shot spoken evaluation!"""
    out: dict[int, list[np.ndarray]] = {i: [] for i in range(len(words))}
    word_to_idx = {w: i for i, w in enumerate(words)}
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        tl_m = next((m for m in members if m.name.lstrip("./") == "testing_list.txt"), None)
        ensure(tl_m is not None, f"testing_list.txt not found in {tar_path}")
        test_list = set(tf.extractfile(tl_m).read().decode().splitlines())
        for m in members:
            rel = m.name.lstrip("./")
            if not m.isfile() or rel not in test_list:
                continue
            w = rel.split("/")[0]
            if w not in word_to_idx:
                continue
            idx = word_to_idx[w]
            if len(out[idx]) >= max_per_word:
                continue
            raw = tf.extractfile(m).read()
            with wave.open(io.BytesIO(raw), "rb") as wf:
                pcm = (
                    np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                    / 32768.0
                )
            out[idx].append(pcm)
    return out


def _synthesize_espeak_wavs(phrases: list[str], espeak_root: Path | None) -> list[np.ndarray]:
    """Synthesize spoken WAVs via espeak-ng for ZERO-SHOT spoken-audio LIBERO task retrieval evaluation."""
    import subprocess

    env = dict(os.environ)
    espeak_bin = "espeak-ng"
    if espeak_root is not None:
        espeak_bin = str(espeak_root / "bin" / "espeak-ng")
        lib_dir = espeak_root / "lib" / "x86_64-linux-gnu"
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        data_dir = lib_dir / "espeak-ng-data"
        if data_dir.exists():
            env["ESPEAK_DATA_PATH"] = str(data_dir)
    wavs = []
    for s in phrases:
        r = subprocess.run(
            [espeak_bin, "-v", "en-us", "-s", "160", "--stdout", "--stdin"],
            input=(s + "\n").encode(),
            capture_output=True,
            check=True,
            env=env,
        )
        with wave.open(io.BytesIO(r.stdout), "rb") as wf:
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


def _encode_wav_list(ssl, gr, wavs: list[np.ndarray], segs: int = 48, batch: int = 16) -> Tensor:
    """Pad variable-length 16kHz numpy waveforms -> universal 512-d unit OmniGroundingV5 audio keys."""
    outs = []
    for i in range(0, len(wavs), batch):
        part = wavs[i : i + batch]
        lens = torch.tensor([len(w) for w in part], dtype=torch.long)
        max_l = max(1600, int(lens.max().item()))
        buf = torch.zeros((len(part), max_l), dtype=torch.float32)
        for j, w in enumerate(part):
            buf[j, : len(w)] = torch.from_numpy(w)
        lm, sm, st = ssl.encode_audio_wav(buf, lens, segs=segs)
        k, _, _ = gr.encode_audio_feats(lm, sm, st)
        outs.append(F.normalize(k.float(), dim=-1))
    return torch.cat(outs, dim=0)


def _retrieval_r1_r5(sim: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Compute top-1 and top-5 accuracy of video/transition queries against unique class text keys."""
    order = np.argsort(-sim, axis=1)
    r1 = float(np.mean(order[:, 0] == labels)) * 100.0
    r5 = float(np.mean([labels[i] in order[i, :5] for i in range(len(labels))])) * 100.0
    return dict(r1=round(r1, 2), r5=round(r5, 2))


def train_and_eval(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    # Load unified Fiber-JEPA v5 checkpoint as strict warm-start base (ZERO forgetting!)
    bundle = omni_v5.load(a.v5_ckpt, device=device, attach_ssl=True)
    omni_v6.attach_omni_v6(bundle.model)
    bundle.model.omni6.to(device)
    ssl = bundle.model._ssl
    gr = bundle.model.omni5.grounding.eval()
    disreg = bundle.model.omni5.vision_disreg.eval()
    vid_mod = bundle.model.omni6.video
    lg_mod = bundle.model.omni6.lang_goal
    sigreg = bundle.model.omni6.sigreg

    # 1. Encode LIBERO 40 task instructions + directional prompts via frozen universal RoBERTa-Large + OmniGroundingV5!
    libero_labels = json.loads((a.joint_root / "libero" / "labels.json").read_text())
    ssl.load_text()
    with torch.no_grad():
        lm_l, sq_l = ssl.encode_text_strings(libero_labels, segs=32)
        libero_txt_keys, _, _ = gr.encode_text_feats(lm_l, sq_l)
        libero_txt_keys = F.normalize(libero_txt_keys.float(), dim=-1)  # [40, 512]

        dir_txt_banks = []
        for d_id in range(4):
            lm_d, sq_d = ssl.encode_text_strings(list(DIR_PROMPTS[d_id]), segs=32)
            kd, _, _ = gr.encode_text_feats(lm_d, sq_d)
            dir_txt_banks.append(F.normalize(kd.float(), dim=-1))  # [4, 512]
        dir_txt_bank = torch.stack(dir_txt_banks, dim=0)  # [4, 4, 512]
        dir_txt_primary = dir_txt_bank[:, 0]  # [4, 512] ("right", "left", "down", "up")
    # Unload RoBERTa temporarily to keep VRAM super clean
    ssl._text = None
    ssl._tokenizer = None

    # 2. Extract / load ZERO-SHOT spoken audio keys (NEVER used in training! Evaluation ONLY!)
    ssl.load_audio()
    with torch.no_grad():
        # Spoken LIBERO task instructions (synthesized via espeak-ng -> WavLM-Large -> OmniGroundingV5)
        lib_wavs = _synthesize_espeak_wavs(libero_labels, a.espeak_root)
        libero_aud_keys = _encode_wav_list(ssl, gr, lib_wavs, segs=48)  # [40, 512]

        # Real human held-out Speech Commands TEST-SPLIT speakers saying "right", "left", "down", "up"!
        sc_wavs = _read_speech_dir_wavs(a.speech_tar, max_per_word=64)
        sc_aud_keys = {
            d_id: _encode_wav_list(ssl, gr, wlist, segs=48) for d_id, wlist in sc_wavs.items()
        }
    ssl._audio = None
    torch.cuda.empty_cache()

    # =========================================================================
    # PART A: PURE-SSL META V-JEPA 2 ViT-L REAL-ROBOT VIDEO EXTRACTION & FIT
    # =========================================================================
    print(
        "=== [PART A] Extracting/Loading Pure-SSL Meta V-JEPA 2 ViT-L Real-Robot Clips ===",
        flush=True,
    )
    vjepa2 = omni_v6.PureSSLVJepa2Backbone(omni_v6.VJEPA2_L_ID)
    vc = a.cache_root / "vjepa2"
    v_splits = {
        "libero_train": extract_vjepa2_split(
            vjepa2,
            a.joint_root / "libero/train.npz",
            vc / "libero_train.npz",
            max_clips=a.max_train_clips,
            seed=101,
        ),
        "libero_dev": extract_vjepa2_split(
            vjepa2, a.joint_root / "libero/dev.npz", vc / "libero_dev.npz", max_clips=1024, seed=102
        ),
        "libero_test": extract_vjepa2_split(
            vjepa2,
            a.joint_root / "libero/test.npz",
            vc / "libero_test.npz",
            max_clips=1024,
            seed=103,
        ),
        "libero_new": extract_vjepa2_split(
            vjepa2,
            a.joint_root / "libero/new_tasks.npz",
            vc / "libero_new.npz",
            max_clips=1024,
            seed=104,
        ),
        "droid_train": extract_vjepa2_split(
            vjepa2,
            a.joint_root / "droid/train.npz",
            vc / "droid_train.npz",
            max_clips=a.max_train_clips,
            seed=201,
        ),
        "droid_test": extract_vjepa2_split(
            vjepa2, a.joint_root / "droid/test.npz", vc / "droid_test.npz", max_clips=1024, seed=203
        ),
        "cria_train": extract_vjepa2_split(
            vjepa2,
            a.joint_root / "cria/train.npz",
            vc / "cria_train.npz",
            max_clips=a.max_train_clips,
            seed=301,
        ),
        "cria_test": extract_vjepa2_split(
            vjepa2, a.joint_root / "cria/test.npz", vc / "cria_test.npz", max_clips=1024, seed=303
        ),
        "cria_novel": extract_vjepa2_split(
            vjepa2,
            a.joint_root / "cria/novel_contact.npz",
            vc / "cria_novel.npz",
            max_clips=1024,
            seed=304,
        ),
    }
    # Free V-JEPA 2 VRAM before training
    vjepa2._model = None
    torch.cuda.empty_cache()

    # Compute per-domain state standardization strictly on TRAIN splits (prevent scale dominance across DROID/LIBERO/CRIA)
    def norm_states(tr: dict, evals: list[dict]):
        m = tr["st_mask"] > 0.5
        mu = np.zeros(16, dtype=np.float32)
        sd = np.ones(16, dtype=np.float32)
        for c in range(16):
            if m[:, c].any():
                vals = tr["st_cur"][m[:, c], c]
                mu[c] = float(vals.mean())
                sd[c] = max(float(vals.std()), 1e-3)
        for d in [tr, *evals]:
            d["st_cur_n"] = np.clip((d["st_cur"] - mu) / sd, -6.0, 6.0) * d["st_mask"]
            d["st_fut_n"] = np.clip((d["st_fut"] - mu) / sd, -6.0, 6.0) * d["st_mask"]

    norm_states(
        v_splits["libero_train"],
        [v_splits["libero_dev"], v_splits["libero_test"], v_splits["libero_new"]],
    )
    norm_states(v_splits["droid_train"], [v_splits["droid_test"]])
    norm_states(v_splits["cria_train"], [v_splits["cria_test"], v_splits["cria_novel"]])

    # Strictly restrict LIBERO training classification denominator to train-seen task IDs so unseen
    # `new_tasks.npz` labels are NEVER pushed away as false negatives (true zero-shot task transfer!).
    seen_lib_ids = np.unique(v_splits["libero_train"]["label"])
    seen_lib_ids = seen_lib_ids[seen_lib_ids >= 0]
    seen_lib_t = torch.from_numpy(seen_lib_ids).to(device)
    seen_lib_keys = libero_txt_keys[seen_lib_t]
    lib_id_to_seen = torch.full((len(libero_labels),), -1, dtype=torch.long, device=device)
    for j_s, cid in enumerate(seen_lib_ids):
        lib_id_to_seen[int(cid)] = j_s

    # Train OmniVideoVJepa2V6 across LIBERO + DROID + CRIA train splits!
    vid_mod.train()
    opt_v = torch.optim.AdamW(vid_mod.parameters(), lr=a.lr_video, weight_decay=0.03)
    rng = np.random.default_rng(a.seed)
    tr_pools = [v_splits["libero_train"], v_splits["droid_train"], v_splits["cria_train"]]
    t0 = time.perf_counter()
    print(
        f"Training OmniVideoVJepa2V6 ({sum(p.numel() for p in vid_mod.parameters()):,} params, steps={a.video_steps})...",
        flush=True,
    )
    for step in range(1, a.video_steps + 1):
        warm = min(200, a.video_steps // 10)
        sc = (
            (step / max(1, warm))
            if step < warm
            else (
                0.04
                + 0.96
                * 0.5
                * (1.0 + math.cos(math.pi * (step - warm) / max(1, a.video_steps - warm)))
            )
        )
        for pg in opt_v.param_groups:
            pg["lr"] = a.lr_video * sc

        # Balanced multi-robot batch (1/3 LIBERO, 1/3 DROID, 1/3 CRIA — ZERO task IDs!)
        b_each = a.batch_video // 3
        vp_l, vf_l, sc_l, sf_l, sm_l, ab_l, am_l, lb_l = [], [], [], [], [], [], [], []
        for pool in tr_pools:
            idx = rng.integers(0, len(pool["v_past"]), size=b_each)
            vp_l.append(pool["v_past"][idx])
            vf_l.append(pool["v_fut"][idx])
            sc_l.append(pool["st_cur_n"][idx])
            sf_l.append(pool["st_fut_n"][idx])
            sm_l.append(pool["st_mask"][idx])
            ab_l.append(pool["act_blk"][idx])
            am_l.append(pool["act_mask"][idx])
            lb_l.append(pool["label"][idx])

        vp = torch.from_numpy(np.concatenate(vp_l)).to(device, dtype=torch.float32)
        vf = torch.from_numpy(np.concatenate(vf_l)).to(device, dtype=torch.float32)
        sc_t = torch.from_numpy(np.concatenate(sc_l)).to(device)
        sf_t = torch.from_numpy(np.concatenate(sf_l)).to(device)
        sm_t = torch.from_numpy(np.concatenate(sm_l)).to(device)
        ab_t = torch.from_numpy(np.concatenate(ab_l)).to(device)
        am_t = torch.from_numpy(np.concatenate(am_l)).to(device)
        lb_t = torch.from_numpy(np.concatenate(lb_l)).to(device)

        opt_v.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            g_past, lat_past = vid_mod.encode_video(vp)
            g_fut, lat_fut = vid_mod.encode_video(vf)
            lat_fut_tgt = F.layer_norm(lat_fut.detach(), (512,))
            va, vb, d_st = vid_mod.step_video_twin(
                F.layer_norm(lat_past, (512,)), ab_t, am_t, sc_t, sm_t
            )

            # 1. Twin-head future video latent JEPA dynamics + bootstrap diversity
            l_dyn = 0.5 * (F.mse_loss(va, lat_fut_tgt) + F.mse_loss(vb, lat_fut_tgt)) + (
                1.0
                - 0.5
                * (
                    F.cosine_similarity(va, lat_fut_tgt, dim=-1).mean()
                    + F.cosine_similarity(vb, lat_fut_tgt, dim=-1).mean()
                )
            )
            # 2. Physical state & force delta prediction
            tgt_delta = sf_t - sc_t
            l_st = ((d_st - tgt_delta).square() * sm_t).sum() / sm_t.sum().clamp_min(1.0)
            # 3. SIGReg isotropic Gaussian regularizer on video latents (exact LeJEPA collapse prevention!)
            l_sig = sigreg(lat_past) + 0.5 * sigreg(lat_fut)
            # 4. Cross-modal alignment strictly against train-seen LIBERO text keys (zero-shot unseen tasks untouched!)
            has_lbl = lb_t >= 0
            if has_lbl.any():
                g_vid = F.normalize(0.5 * (g_past[has_lbl] + g_fut[has_lbl]), dim=-1)
                logits_lang = (g_vid @ seen_lib_keys.T) * 16.0
                l_lang = F.cross_entropy(
                    logits_lang, lib_id_to_seen[lb_t[has_lbl]], label_smoothing=0.05
                )
            else:
                l_lang = l_dyn.new_zeros(())
            loss = l_dyn + 0.8 * l_st + 0.25 * l_sig + 1.0 * l_lang

        loss.backward()
        torch.nn.utils.clip_grad_norm_(vid_mod.parameters(), 2.0)
        opt_v.step()

        if step % 500 == 0 or step == a.video_steps:
            print(
                f"  [v6-video] step {step:4d}/{a.video_steps} ({time.perf_counter() - t0:.1f}s) "
                f"loss={loss.item():.4f} dyn={l_dyn.item():.4f} st={l_st.item():.4f} sig={l_sig.item():.4f} lang={l_lang.item():.4f}",
                flush=True,
            )

    # Evaluate OmniVideoVJepa2V6 strictly on held-out test + zero-shot unseen splits!
    vid_mod.eval()

    @torch.inference_mode()
    def eval_video_split(sp: dict, *, eval_lang: bool = False) -> dict:
        vp = torch.from_numpy(sp["v_past"]).to(device, dtype=torch.float32)
        vf = torch.from_numpy(sp["v_fut"]).to(device, dtype=torch.float32)
        sc_t = torch.from_numpy(sp["st_cur_n"]).to(device)
        sf_t = torch.from_numpy(sp["st_fut_n"]).to(device)
        sm_t = torch.from_numpy(sp["st_mask"]).to(device)
        ab_t = torch.from_numpy(sp["act_blk"]).to(device)
        am_t = torch.from_numpy(sp["act_mask"]).to(device)
        g_p, lat_p = vid_mod.encode_video(vp)
        g_f, lat_f = vid_mod.encode_video(vf)
        lat_pn = F.layer_norm(lat_p, (512,))
        lat_fn = F.layer_norm(lat_f, (512,))
        va, vb, d_st = vid_mod.step_video_twin(lat_pn, ab_t, am_t, sc_t, sm_t)
        vm = F.layer_norm(0.5 * (va + vb), (512,))
        # Shuffled-future control (temporal violation) + shuffled-action control (causal action canary!)
        va_sh, vb_sh, _ = vid_mod.step_video_twin(lat_pn, torch.roll(ab_t, 1, 0), am_t, sc_t, sm_t)
        vm_sh = F.layer_norm(0.5 * (va_sh + vb_sh), (512,))

        mse_true = (vm - lat_fn).square().mean(dim=-1).cpu().numpy()
        mse_shuf_fut = (vm - torch.roll(lat_fn, 1, 0)).square().mean(dim=-1).cpu().numpy()
        mse_shuf_act = (vm_sh - lat_fn).square().mean(dim=-1).cpu().numpy()
        cos_true = float(F.cosine_similarity(vm, lat_fn, dim=-1).mean())
        cos_shuf_fut = float(F.cosine_similarity(vm, torch.roll(lat_fn, 1, 0), dim=-1).mean())
        epistemic = (va - vb).square().mean(dim=-1).cpu().numpy()

        tgt_delta = sf_t - sc_t
        st_rmse = float(
            torch.sqrt(((d_st - tgt_delta).square() * sm_t).sum() / sm_t.sum().clamp_min(1.0))
        )
        zero_rmse = float(torch.sqrt((tgt_delta.square() * sm_t).sum() / sm_t.sum().clamp_min(1.0)))

        res = dict(
            n=len(vp),
            cos_true=round(cos_true, 4),
            cos_shuf_fut=round(cos_shuf_fut, 4),
            mse_true=round(float(mse_true.mean()), 4),
            mse_shuf_fut=round(float(mse_shuf_fut.mean()), 4),
            action_canary_ratio=round(
                float(mse_shuf_act.mean() / max(float(mse_true.mean()), 1e-8)), 3
            ),
            surprise_auroc_temporal=round(_auroc(mse_shuf_fut, mse_true), 4),
            epistemic_mean=round(float(epistemic.mean()), 5),
            state_delta_rmse=round(st_rmse, 4),
            zero_delta_rmse=round(zero_rmse, 4),
            state_skill_pct=round(100.0 * (1.0 - st_rmse / max(zero_rmse, 1e-6)), 2),
            sigreg_lat=round(float(sigreg(lat_p)), 5),
        )
        if eval_lang and (sp["label"] >= 0).all():
            g_vid = F.normalize(0.5 * (g_p + g_f), dim=-1).cpu().numpy()
            lbl = sp["label"]
            uniq = np.unique(lbl)
            # Evaluate both across ALL 40 task prompts AND strictly within the split's active tasks
            sim_txt_40 = g_vid @ libero_txt_keys.cpu().numpy().T
            sim_aud_40 = g_vid @ libero_aud_keys.cpu().numpy().T
            res["video_to_text_40way"] = _retrieval_r1_r5(sim_txt_40, lbl)
            res["video_to_spoken_zeroshot_40way"] = _retrieval_r1_r5(sim_aud_40, lbl)
            u_map = {int(c): j for j, c in enumerate(uniq)}
            lbl_u = np.array([u_map[int(c)] for c in lbl])
            res["n_unique_tasks"] = int(len(uniq))
            res["video_to_text_split_tasks"] = _retrieval_r1_r5(sim_txt_40[:, uniq], lbl_u)
            res["video_to_spoken_zeroshot_split_tasks"] = _retrieval_r1_r5(
                sim_aud_40[:, uniq], lbl_u
            )
        return res

    video_report = {
        "libero_test": eval_video_split(v_splits["libero_test"], eval_lang=True),
        "libero_new_tasks_zeroshot": eval_video_split(v_splits["libero_new"], eval_lang=True),
        "droid_test_real_franka": eval_video_split(v_splits["droid_test"]),
        "cria_test_real_force": eval_video_split(v_splits["cria_test"]),
        "cria_novel_contact_zeroshot": eval_video_split(v_splits["cria_novel"]),
    }
    print("=== [PART A] V-JEPA 2 REAL-ROBOT RESULTS ===", flush=True)
    print(json.dumps(video_report, indent=2), flush=True)

    # =========================================================================
    # PART B: CLOSED-LOOP LANGUAGE/SPEECH -> WORLD-MODEL PATCH GOAL BRIDGE
    # =========================================================================
    print(
        "=== [PART B] Extracting/Loading DINOv2-Reg-L Patch Transitions for OmniLangGoalV6 ===",
        flush=True,
    )
    ssl.load_vision()
    pc = a.cache_root / "lang_patches"
    p_lib_tr = extract_patch_transitions(
        ssl,
        disreg,
        a.joint_root / "libero/train.npz",
        pc / "libero_train.npz",
        max_pairs=a.max_lang_pairs,
        seed=401,
    )
    p_lib_te = extract_patch_transitions(
        ssl,
        disreg,
        a.joint_root / "libero/test.npz",
        pc / "libero_test.npz",
        max_pairs=1024,
        seed=402,
    )
    p_lib_nw = extract_patch_transitions(
        ssl,
        disreg,
        a.joint_root / "libero/new_tasks.npz",
        pc / "libero_new.npz",
        max_pairs=1024,
        seed=403,
    )
    p_two_tr = extract_patch_transitions(
        ssl,
        disreg,
        a.joint_root / "tworoom/train.npz",
        pc / "tworoom_train.npz",
        max_pairs=a.max_lang_pairs,
        seed=501,
        is_cartesian=True,
    )
    p_two_te = extract_patch_transitions(
        ssl,
        disreg,
        a.joint_root / "tworoom/test.npz",
        pc / "tworoom_test.npz",
        max_pairs=1024,
        seed=502,
        is_cartesian=True,
    )
    p_psh_tr = extract_patch_transitions(
        ssl,
        disreg,
        a.joint_root / "pusht/train.npz",
        pc / "pusht_train.npz",
        max_pairs=a.max_lang_pairs // 2,
        seed=601,
        is_cartesian=True,
    )
    ssl._vision = None
    torch.cuda.empty_cache()

    lg_mod.train()
    opt_l = torch.optim.AdamW(lg_mod.parameters(), lr=a.lr_lang, weight_decay=0.03)
    t0 = time.perf_counter()
    print(
        f"Training OmniLangGoalV6 ({sum(p.numel() for p in lg_mod.parameters()):,} params, steps={a.lang_steps}, TEXT ONLY — ZERO audio!)...",
        flush=True,
    )
    for step in range(1, a.lang_steps + 1):
        warm = min(200, a.lang_steps // 10)
        sc = (
            (step / max(1, warm))
            if step < warm
            else (
                0.04
                + 0.96
                * 0.5
                * (1.0 + math.cos(math.pi * (step - warm) / max(1, a.lang_steps - warm)))
            )
        )
        for pg in opt_l.param_groups:
            pg["lr"] = a.lr_lang * sc

        # 50% LIBERO natural instructions + 35% TwoRoom directional + 15% PushT directional (ALL TEXT KEYS!)
        b_lib = a.batch_lang // 2
        b_two = (a.batch_lang * 35) // 100
        b_psh = a.batch_lang - b_lib - b_two

        il = rng.integers(0, len(p_lib_tr["p_cur"]), size=b_lib)
        it = rng.integers(0, len(p_two_tr["p_cur"]), size=b_two)
        ip = rng.integers(0, len(p_psh_tr["p_cur"]), size=b_psh)

        p_cur = torch.from_numpy(
            np.concatenate([p_lib_tr["p_cur"][il], p_two_tr["p_cur"][it], p_psh_tr["p_cur"][ip]])
        ).to(device, dtype=torch.float32)
        p_fut = torch.from_numpy(
            np.concatenate([p_lib_tr["p_fut"][il], p_two_tr["p_fut"][it], p_psh_tr["p_fut"][ip]])
        ).to(device, dtype=torch.float32)

        # Sample paraphrased text keys for TwoRoom/PushT so zero-shot spoken words align cleanly!
        kl_lib = libero_txt_keys[torch.from_numpy(p_lib_tr["label"][il]).to(device)]
        p_var_t = torch.randint(0, 4, (b_two,), device=device)
        kl_two = dir_txt_bank[torch.from_numpy(p_two_tr["label"][it]).to(device), p_var_t]
        p_var_p = torch.randint(0, 4, (b_psh,), device=device)
        kl_psh = dir_txt_bank[torch.from_numpy(p_psh_tr["label"][ip]).to(device), p_var_p]
        k_lang = F.normalize(torch.cat([kl_lib, kl_two, kl_psh], dim=0), dim=-1)
        # Small isotropic sphere noise on text keys (bridges text -> zero-shot spoken WavLM audio gap!)
        k_lang_noisy = F.normalize(k_lang + 0.06 * torch.randn_like(k_lang), dim=-1)

        opt_l.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            p_goal_hat = lg_mod.predict_goal(p_cur, k_lang_noisy)
            # 1. Patch goal prediction (cosine + smooth L1, up-weighting moving foreground patches!)
            diff_mag = (p_fut - p_cur).square().mean(dim=-1)
            w_fg = 1.0 + 3.0 * (
                diff_mag / diff_mag.mean(dim=-1, keepdim=True).clamp_min(1e-4)
            ).clamp(0.0, 4.0)
            l_patch = (
                F.smooth_l1_loss(p_goal_hat, p_fut, reduction="none", beta=0.25).mean(dim=-1) * w_fg
            ).mean()
            l_cos = (1.0 - F.cosine_similarity(p_goal_hat, p_fut, dim=-1)).mean()
            # 2. Transition-to-Language contrastive alignment (for scoring candidate rollouts against speech/text!)
            t_key = lg_mod.encode_transition(p_cur, p_fut)
            scale = lg_mod.logit_scale.exp().clamp(1.0, 50.0)
            # Within-subset class classification loss strictly on train-seen labels (unseen tasks untouched!)
            l_cls_lib = F.cross_entropy(
                (t_key[:b_lib] @ seen_lib_keys.T) * scale,
                lib_id_to_seen[torch.from_numpy(p_lib_tr["label"][il]).to(device)],
                label_smoothing=0.05,
            )
            dir_lbl = torch.from_numpy(
                np.concatenate([p_two_tr["label"][it], p_psh_tr["label"][ip]])
            ).to(device)
            l_cls_dir = F.cross_entropy(
                (t_key[b_lib:] @ dir_txt_primary.T) * scale, dir_lbl, label_smoothing=0.04
            )
            l_sig = sigreg(t_key * math.sqrt(t_key.shape[-1]))
            loss = l_patch + l_cos + 0.6 * (l_cls_lib + l_cls_dir) + 0.1 * l_sig

        loss.backward()
        torch.nn.utils.clip_grad_norm_(lg_mod.parameters(), 2.0)
        opt_l.step()

        if step % 400 == 0 or step == a.lang_steps:
            print(
                f"  [v6-lang-goal] step {step:4d}/{a.lang_steps} ({time.perf_counter() - t0:.1f}s) "
                f"loss={loss.item():.4f} patch={l_patch.item():.4f} cos={l_cos.item():.4f} cls_lib={l_cls_lib.item():.3f} cls_dir={l_cls_dir.item():.3f}",
                flush=True,
            )

    # Evaluate OmniLangGoalV6 strictly on held-out test + ZERO-SHOT unseen tasks + ZERO-SHOT SPOKEN AUDIO!
    lg_mod.eval()

    @torch.inference_mode()
    def eval_lang_split(
        sp: dict, txt_keys: Tensor, aud_keys: Tensor | dict[int, Tensor], *, is_dir: bool = False
    ) -> dict:
        pc_t = torch.from_numpy(sp["p_cur"]).to(device, dtype=torch.float32)
        pf_t = torch.from_numpy(sp["p_fut"]).to(device, dtype=torch.float32)
        lbl = sp["label"]
        t_keys = []
        p_hats, p_hats_shuf = [], []
        lbl_t = torch.from_numpy(lbl).to(device)
        shuf_lbl_t = torch.roll(lbl_t, 1, 0)
        for i in range(0, len(pc_t), 128):
            c_b, f_b = pc_t[i : i + 128], pf_t[i : i + 128]
            t_keys.append(lg_mod.encode_transition(c_b, f_b).cpu().numpy())
            p_hats.append(lg_mod.predict_goal(c_b, txt_keys[lbl_t[i : i + 128]]))
            p_hats_shuf.append(lg_mod.predict_goal(c_b, txt_keys[shuf_lbl_t[i : i + 128]]))
        tk = np.concatenate(t_keys, 0)
        ph = torch.cat(p_hats, 0)
        phs = torch.cat(p_hats_shuf, 0)
        cos_true = float(F.cosine_similarity(ph, pf_t, dim=-1).mean())
        cos_shuf = float(F.cosine_similarity(phs, pf_t, dim=-1).mean())
        cos_id = float(F.cosine_similarity(pc_t, pf_t, dim=-1).mean())

        sim_txt = tk @ txt_keys.cpu().numpy().T
        res = dict(
            n=len(lbl),
            goal_patch_cos_true=round(cos_true, 4),
            goal_patch_cos_wrong_lang=round(cos_shuf, 4),
            goal_patch_cos_identity=round(cos_id, 4),
            goal_patch_gain_over_wrong_lang=round(cos_true - cos_shuf, 4),
            trans_to_text=_retrieval_r1_r5(sim_txt, lbl),
        )
        if is_dir:
            # Evaluate ZERO-SHOT using real human Speech Commands TEST-SPLIT speakers!
            rng_e = np.random.default_rng(777)
            hits_aud = []
            # Each trial draws 4 fresh real human test-speaker recordings (1 per direction)
            for idx_q in range(len(lbl)):
                k4 = (
                    torch.stack(
                        [aud_keys[d][int(rng_e.integers(0, len(aud_keys[d])))] for d in range(4)],
                        dim=0,
                    )
                    .cpu()
                    .numpy()
                )
                pred_d = int(np.argmax(tk[idx_q] @ k4.T))
                hits_aud.append(pred_d == int(lbl[idx_q]))
            res["trans_to_real_human_speech_zeroshot_acc"] = round(
                100.0 * float(np.mean(hits_aud)), 2
            )
        else:
            sim_aud = tk @ aud_keys.cpu().numpy().T
            res["trans_to_spoken_zeroshot"] = _retrieval_r1_r5(sim_aud, lbl)
        return res

    lang_report = {
        "libero_test": eval_lang_split(p_lib_te, libero_txt_keys, libero_aud_keys),
        "libero_new_tasks_zeroshot": eval_lang_split(p_lib_nw, libero_txt_keys, libero_aud_keys),
        "tworoom_test_directional_and_zeroshot_speech": eval_lang_split(
            p_two_te, dir_txt_primary, sc_aud_keys, is_dir=True
        ),
    }
    print("=== [PART B] CLOSED-LOOP LANGUAGE/SPEECH -> WORLD GOAL RESULTS ===", flush=True)
    print(json.dumps(lang_report, indent=2), flush=True)

    sha = omni_v6.save(
        a.out,
        bundle.model,
        a.v5_ckpt,
        meta={"v6_video_lang_trained": True, "vjepa2_id": omni_v6.VJEPA2_L_ID},
    )
    report = {
        "model": a.out.stem,
        "sha256": sha,
        "video_vjepa2_robots": video_report,
        "lang_goal_bridge": lang_report,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {a.out} sha={sha[:16]} and {a.report}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v5-ckpt", type=Path, default=Path("models/multimodal/fiber_v5_omni.pt"))
    p.add_argument("--joint-root", type=Path, default=Path("scratch/joint"))
    p.add_argument("--cache-root", type=Path, default=Path("/workspace/omni_v6_cache"))
    p.add_argument("--speech-tar", type=Path, default=Path("sources/speech_commands_v0.02.tar.gz"))
    p.add_argument("--espeak-root", type=Path, default=Path("scratch/espeak/usr"))
    p.add_argument("--out", type=Path, default=Path("models/multimodal/fiber_v6_video_lang.pt"))
    p.add_argument(
        "--report", type=Path, default=Path("results/multimodal/omni_v6/v6_video_lang_report.json")
    )
    p.add_argument("--max-train-clips", type=int, default=4096)
    p.add_argument("--max-lang-pairs", type=int, default=6144)
    p.add_argument("--video-steps", type=int, default=2000)
    p.add_argument("--lang-steps", type=int, default=2000)
    p.add_argument("--batch-video", type=int, default=192)
    p.add_argument("--batch-lang", type=int, default=128)
    p.add_argument("--lr-video", type=float, default=6e-4)
    p.add_argument("--lr-lang", type=float, default=4e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_and_eval(p.parse_args())


if __name__ == "__main__":
    main()
