"""Unify all Fiber-JEPA v5 modules into ONE SINGLE UNIVERSAL CHECKPOINT (`fiber_v5_omni.pt`) & evaluate all suites.

Subcommands (ALL evaluated on the EXACT SAME single universal checkpoint SHA-256):
  1. `--merge`          : Merges v3 base + v5 world + v5 grounding (+CTF) + v5 sensor into `fiber_v5_omni.pt`.
  2. `--eval-clock`     : Quantile Clock (`clean`, `flicker`, `flicker_noise`) via DINOv2-Reg-L + VisionDISRegV5
                          (standard sparse chords + zero-parameter noise-canceling coherent cross-chords).
  3. `--eval-tempo`     : Tempo spoken composition & refusal (`paired` unseen voices & phrases) via frozen
                          WavLM-Large (48-seg) + RoBERTa-Large (32-seg) + 12 slots = 60 universal tokens.
  4. `--eval-speech`    : Speech Commands v0.02 official speaker-disjoint `test` (11,005 clips, 35 words):
                          zero-shot cosine + frozen ridge linear probe fit strictly on `train`.
  5. `--eval-grounding` : SpokenCOCO 5K `val` + Zero-Shot Flickr8k (`single_vec`, `blend_maxsim`, `omni_ctf`,
                          `mel_fallback`) + COCO 80-Class Object Probe (`val`).
  6. `--eval-canary`    : 32-step (8-block) twin-head `wm-canary` + epistemic uncertainty separation +
                          0..32-step `OmniValueCriticV5` monotonicity audit across all 4 sims.
  7. `--eval-outside`   : Strictly causal Multi-Timescale `DeltaFiberMemoryV5` on 208,747 Outside test origins.
  8. `--eval-wisdm`     : WISDM 6-axis IMU unseen phone `test` + zero-shot `watch` from unified checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiberjepa import omni_v5, v3

from .robot_data import ensure


def do_merge(a):
    """Merge v5 world + grounding (+CTF) + sensor into ONE single universal checkpoint `fiber_v5_omni.pt`."""
    base = v3.load(a.base, device="cpu")
    omni_v5.attach_omni_v5(base.model)
    w_bundle = omni_v5.load(a.world_ckpt, device="cpu")
    g_bundle = omni_v5.load(a.grounding_ckpt, device="cpu")

    base.model.omni5.vision_disreg.load_state_dict(
        w_bundle.model.omni5.vision_disreg.state_dict(), strict=True
    )
    base.model.omni5.world.load_state_dict(w_bundle.model.omni5.world.state_dict(), strict=True)
    base.model.omni5.flow.load_state_dict(w_bundle.model.omni5.flow.state_dict(), strict=True)
    base.model.omni5.critic.load_state_dict(w_bundle.model.omni5.critic.state_dict(), strict=True)
    base.model.omni5.geom.load_state_dict(w_bundle.model.omni5.geom.state_dict(), strict=True)
    base.model.omni5.grounding.load_state_dict(
        g_bundle.model.omni5.grounding.state_dict(), strict=True
    )

    sensor_meta = {}
    sensor_sha = None
    if a.sensor_ckpt is not None and a.sensor_ckpt.exists():
        s_bundle = omni_v5.load(a.sensor_ckpt, device="cpu")
        base.model.omni5.sensor.load_state_dict(
            s_bundle.model.omni5.sensor.state_dict(), strict=True
        )
        sensor_sha = s_bundle.info["sha256"]
        s_raw_meta = (
            s_bundle.info.get("meta", {}) if isinstance(s_bundle.info.get("meta"), dict) else {}
        )
        for k in ("sensor_mean_8ch", "sensor_std_8ch", "sensor_wisdm_steps"):
            if k in s_raw_meta:
                sensor_meta[k] = s_raw_meta[k]

    g_raw_meta = (
        g_bundle.info.get("meta", {}) if isinstance(g_bundle.info.get("meta"), dict) else {}
    )
    meta = {
        "universal_checkpoint": True,
        "version": "fiber-v5-omni",
        "base_v3_sha256": base.info["sha256"],
        "world_source_sha256": w_bundle.info["sha256"],
        "grounding_source_sha256": g_bundle.info["sha256"],
        "sensor_source_sha256": sensor_sha,
        "ctf_alpha": g_raw_meta.get("ctf_alpha", 0.25),
        "pure_ssl_backbones": {
            "vision": omni_v5.DINOV2_L_ID,
            "audio": omni_v5.WAVLM_L_ID,
            "text": omni_v5.ROBERTA_L_ID,
        },
        "zero_task_ids": True,
        **sensor_meta,
    }
    sha = omni_v5.save(a.out, base.model, a.base, meta=meta)
    chk = omni_v5.load(a.out, sha256=sha, device="cpu")
    print(
        f"MERGED ONE SINGLE UNIVERSAL V5 CHECKPOINT: {a.out}\n"
        f"  sha256          = {sha}\n"
        f"  trainable_params= {chk.info['count']:,} (omni5={chk.info['omni5_params']:,})\n"
        f"  size_mb         = {a.out.stat().st_size / 1e6:.2f}",
        flush=True,
    )


def _zscore_frames(frames: np.ndarray) -> np.ndarray:
    """Zero-parameter per-frame spatial z-score canceling multiplicative gain & offset flicker."""
    xf = frames.astype(np.float32)
    mean = xf.mean(axis=(2, 3), keepdims=True)
    std = xf.std(axis=(2, 3), keepdims=True)
    z = (xf - mean) / np.maximum(std, 1.0)
    return np.clip(np.round(z * 48.0 + 128.0), 0, 255).astype(np.uint8)


@torch.inference_mode()
def do_eval_clock(a):
    """Evaluate frozen universal Fiber-JEPA v5 on Quantile Clock (`clean`, `flicker`, `flicker_noise`).

    Follows the exact pre-existing `clock_robust.py` zero-tuning protocol (`sparse_patch_chords` on raw
    and `zscore_frames` plus matched `pixel_l1` and `pixel_z_l1` controls — zero test-set tuning!).
    """
    from fiberjepa import clock

    from . import tempo_scoring as score

    views = {"reference": (0, 0), "angle": (0, 1), "pace": (1, 0), "both": (1, 1), "arc": (2, 1)}

    def sparse_chords(tokens: np.ndarray, top_k: int = 32) -> tuple[np.ndarray, np.ndarray]:
        x = tokens.astype(np.float64)
        x_norm = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)
        res = []
        for lag in (1, 2):
            d = np.linalg.norm(x_norm[:, lag:] - x_norm[:, :-lag], axis=-1)
            bg = np.median(d, axis=-1, keepdims=True)
            excess = np.maximum(0.0, d - bg)
            k = min(top_k, excess.shape[-1])
            top = np.partition(excess, -k, axis=-1)[..., -k:]
            res.append(top.sum(-1) + 1e-9)
        return res[0], res[1]

    def perturb(frames: np.ndarray, mode: str, seed: int) -> np.ndarray:
        if mode == "clean":
            return frames
        rng = np.random.default_rng(seed)
        x = frames.astype(np.float32)
        n, t = x.shape[:2]
        if mode == "flicker":
            phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
            ts = np.arange(t)[None, :]
            gain = 1.0 + 0.14 * np.sin(2 * np.pi * ts / 11.0 + phase) + rng.normal(0, 0.03, (n, t))
            off = rng.normal(0, 8.0, (n, t))
            x = (x - 128.0) * gain[:, :, None, None, None] + 128.0 + off[:, :, None, None, None]
        elif mode == "flicker_noise":
            phase = rng.uniform(0, 2 * np.pi, size=(n, 1))
            ts = np.arange(t)[None, :]
            gain = 1.0 + 0.12 * np.sin(2 * np.pi * ts / 9.0 + phase) + rng.normal(0, 0.025, (n, t))
            x = (
                (x - 128.0) * gain[:, :, None, None, None]
                + 128.0
                + rng.normal(0, 8.0, size=x.shape)
            )
        return np.clip(np.round(x), 0, 255).astype(np.uint8)

    device = torch.device(a.device)
    bundle = omni_v5.load(a.eval_clock, device=device, attach_ssl=True)
    bundle.model._ssl.load_vision()
    ssl = bundle.model._ssl
    disreg = bundle.model.omni5.vision_disreg

    clock_root = Path("results/multimodal/clock")
    with np.load(clock_root / "chords" / "teach.npz", allow_pickle=False) as tf:
        wrist_one, wrist_two = tf["one"][0], tf["two"][0]
    qc = clock.QuantileClock.fit(clock.fractions(wrist_one, wrist_two))
    files = sorted((clock_root / "reaches").glob("*.npz"))
    ensure(len(files) > 0, f"No clock reaches found in {clock_root / 'reaches'}")
    summary = {"model": a.eval_clock.stem, "sha256": bundle.info["sha256"]}

    methods = (
        "pixel_l1",
        "pixel_z_l1",
        "v3_z_sparse16",
        "v5_dino_sparse16",
        "v5_disreg_sparse16",
        "v5_z_dino_sparse16",
        "v5_z_disreg_sparse16",
    )
    for mode in ("clean", "flicker", "flicker_noise"):
        summary[mode] = {}
        for split in ("both", "arc"):
            m_idx, az = views[split]
            out = {k: ([], []) for k in methods}
            codes = []
            for idx, fpath in enumerate(files):
                with np.load(fpath, allow_pickle=False) as d:
                    raw = d["varied" if az else "fixed"][m_idx]
                    codes.append(d["codes"])
                fr = perturb(raw, mode, seed=91000 + idx * 17)
                fr_z = _zscore_frames(fr)
                n, t = fr.shape[:2]
                for pname, arr in (("pixel_l1", fr), ("pixel_z_l1", fr_z)):
                    pf = arr.reshape(n, t, -1).astype(np.float64)
                    out[pname][0].append(np.abs(pf[:, 1:] - pf[:, :-1]).sum(-1))
                    out[pname][1].append(np.abs(pf[:, 2:] - pf[:, :-2]).sum(-1))

                # 1. Built-in v3 local 16x16 stem on z-scored frames (exact clock_robust.py protocol)
                flat_z = torch.from_numpy(fr_z).flatten(0, 1)
                f16_list = []
                for j in range(0, len(flat_z), 512):
                    f16, _ = v3.extract_rgb_multiscale(bundle.model, flat_z[j : j + 512].to(device))
                    f16_list.append(f16.flatten(2).transpose(1, 2).cpu().numpy())
                v3_tok = np.concatenate(f16_list, 0).reshape(n, t, 256, -1)
                c1, c2 = sparse_chords(v3_tok, top_k=32)
                out["v3_z_sparse16"][0].append(c1)
                out["v3_z_sparse16"][1].append(c2)

                # 2. DINOv2-Reg-Large + VisionDISRegV5 on raw AND z-scored frames (exact sparse_chords!)
                flat_raw = torch.from_numpy(fr).flatten(0, 1)
                dr_chunks, pr_chunks, dz_chunks, pz_chunks = [], [], [], []
                for j in range(0, len(flat_raw), 256):
                    _, d_raw = ssl.encode_rgb_world(flat_raw[j : j + 256])
                    p_raw = disreg.encode_patches(d_raw)
                    dr_chunks.append(F.normalize(d_raw, dim=-1).cpu().numpy())
                    pr_chunks.append(p_raw.cpu().numpy())
                    _, d_z = ssl.encode_rgb_world(flat_z[j : j + 256])
                    p_z = disreg.encode_patches(d_z)
                    dz_chunks.append(F.normalize(d_z, dim=-1).cpu().numpy())
                    pz_chunks.append(p_z.cpu().numpy())
                v_dr = np.concatenate(dr_chunks, 0).reshape(n, t, 256, -1)
                v_pr = np.concatenate(pr_chunks, 0).reshape(n, t, 256, -1)
                v_dz = np.concatenate(dz_chunks, 0).reshape(n, t, 256, -1)
                v_pz = np.concatenate(pz_chunks, 0).reshape(n, t, 256, -1)

                for name, tok in (
                    ("v5_dino_sparse16", v_dr),
                    ("v5_disreg_sparse16", v_pr),
                    ("v5_z_dino_sparse16", v_dz),
                    ("v5_z_disreg_sparse16", v_pz),
                ):
                    l1, l2 = sparse_chords(tok, top_k=32)
                    out[name][0].append(l1)
                    out[name][1].append(l2)

            codes_arr = np.stack(codes)
            hold = np.isin(codes_arr, [1, 5])
            row, hits = {}, {}
            for k, (l1, l2) in out.items():
                one, two = np.stack(l1), np.stack(l2)
                w = clock.fractions(one, two)
                est = qc.read(w)
                h = (est.code == codes_arr).astype(float)
                hits[k] = h
                row[k] = dict(
                    all=round(100.0 * float(h.mean()), 2),
                    withheld=round(100.0 * float(h[hold].mean()), 2),
                    alpha=round(float(clock.exponent(one, two).mean()), 3),
                )
            for k in (
                "v3_z_sparse16",
                "v5_dino_sparse16",
                "v5_disreg_sparse16",
                "v5_z_dino_sparse16",
                "v5_z_disreg_sparse16",
            ):
                row[f"{k}_minus_pixel_l1"] = score.interval((hits[k] - hits["pixel_l1"]).mean(1))
                row[f"{k}_minus_pixel_z_l1"] = score.interval(
                    (hits[k] - hits["pixel_z_l1"]).mean(1)
                )
            summary[mode][split] = row
            print(
                f"[v5-clock] {mode:13s} {split:5s} "
                + " | ".join(
                    f"{k}={v['all']}% (hold={v['withheld']}%)" for k, v in row.items() if "all" in v
                ),
                flush=True,
            )

    out_path = a.out or Path("results/multimodal/omni_v5/v5_omni_clock.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", out_path, flush=True)


class OmniTempoReadoutV5(nn.Module):
    """Shared-weight multi-scale Conv1d + 3-query Tempo readout over frozen OmniGroundingV5 tokens."""

    def __init__(
        self, key_dim: int = 512, tok_dim: int = 512, width: int = 160, drop: float = 0.16
    ):
        super().__init__()
        self.register_buffer("center_text", torch.zeros(key_dim))
        self.register_buffer("scale_text", torch.ones(key_dim))
        self.register_buffer("center_audio", torch.zeros(key_dim))
        self.register_buffer("scale_audio", torch.ones(key_dim))
        self.summary = nn.Sequential(
            nn.Dropout(drop), nn.Linear(key_dim, 128), nn.LayerNorm(128), nn.GELU()
        )
        self.tok_proj = nn.Sequential(
            nn.Linear(tok_dim, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(0.10)
        )
        self.local1 = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1),
        )
        self.local2 = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=4, dilation=4),
        )
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        self.combine = nn.Sequential(
            nn.LayerNorm(width + 128),
            nn.Dropout(drop),
            nn.Linear(width + 128, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(0.10),
        )
        self.pace = nn.Linear(128, 3)
        self.steady = nn.Linear(128, 2)
        self.stop = nn.Linear(128, 2)

    @torch.no_grad()
    def calibrate(self, keys: Tensor):
        t = keys[0].float()
        a = keys[1:].reshape(-1, keys.shape[-1]).float()
        self.center_text.copy_(t.mean(0))
        self.scale_text.copy_(t.std(0).clamp_min(1e-3))
        self.center_audio.copy_(a.mean(0))
        self.scale_audio.copy_(a.std(0).clamp_min(1e-3))

    def _encode_view(
        self, key: Tensor, toks: Tensor, is_audio: bool
    ) -> tuple[Tensor, Tensor, Tensor]:
        c = self.center_audio if is_audio else self.center_text
        s = self.scale_audio if is_audio else self.scale_text
        k_norm = ((key.float() - c) / s).clamp(-6.0, 6.0)
        g = self.summary(k_norm)
        h = self.tok_proj(toks.float())
        hc = h.transpose(1, 2)
        h = h + 0.5 * (self.local1(hc) + self.local2(hc)).transpose(1, 2)
        attn = F.softmax(self.score(h), dim=1)
        pooled = torch.einsum("blw,blq->bqw", h, attn)
        z = self.combine(torch.cat((pooled, g[:, None, :].expand(-1, 3, -1)), dim=-1))
        logits = torch.cat((self.pace(z[:, 0]), self.steady(z[:, 1]), self.stop(z[:, 2])), dim=-1)
        return logits, z, attn.transpose(1, 2)

    def encode(self, key: Tensor, slots: Tensor, is_audio: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        a_flag = bool(is_audio[0].item()) if isinstance(is_audio, Tensor) else bool(is_audio)
        return self._encode_view(key, slots, a_flag)

    def forward_text(self, key: Tensor, slots: Tensor):
        return self._encode_view(key, slots, False)

    def forward_audio(self, key: Tensor, slots: Tensor):
        return self._encode_view(key, slots, True)


def _fit_omni_tempo_v5_seed(teach: dict, seed: int, device: torch.device, steps: int = 2000):
    from . import tempo_request_v2 as rv2

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 884211)
    x = teach["keys"].to(device)
    t = teach["tokens"].to(device)
    y = teach["labels"].to(device)
    n_views, n_items = x.shape[:2]

    model = OmniTempoReadoutV5(x.shape[-1], t.shape[-1], width=160, drop=0.16).to(device)
    model.calibrate(x)
    opt = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=0.025)

    for step in range(1, steps + 1):
        sc = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / steps))
        for pg in opt.param_groups:
            pg["lr"] = 1.4e-3 * sc
        idx = torch.randint(n_items, (48,), generator=gen).to(device)
        v1 = torch.randint(1, n_views, (48,), generator=gen).to(device)
        v2 = (v1 + torch.randint(1, n_views - 1, (48,), generator=gen).to(device) - 1) % (
            n_views - 1
        ) + 1
        yi = y[idx]
        xt = x[0, idx] + 0.02 * torch.randn_like(x[0, idx])
        tt = t[0, idx] + 0.02 * torch.randn_like(t[0, idx])
        xv1 = x[v1, idx] + 0.02 * torch.randn_like(x[v1, idx])
        tv1 = t[v1, idx] + 0.02 * torch.randn_like(t[v1, idx])
        xv2 = x[v2, idx] + 0.02 * torch.randn_like(x[v2, idx])
        tv2 = t[v2, idx] + 0.02 * torch.randn_like(t[v2, idx])
        lt, zt, at = model.forward_text(xt, tt)
        lv1, zv1, av1 = model.forward_audio(xv1, tv1)
        lv2, zv2, av2 = model.forward_audio(xv2, tv2)

        loss = (
            rv2._separate_task_loss(lt, yi)
            + rv2._separate_task_loss(lv1, yi)
            + 0.5 * rv2._separate_task_loss(lv2, yi)
            + 0.50 * rv2._factor_masked_align(zv1, zt, lv1, lt, yi)
            + 0.25 * F.mse_loss(zv1, zv2)
            + 0.05 * (rv2._attn_orthogonality(at) + rv2._attn_orthogonality(av1))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    return model.eval()


def do_eval_tempo(a):
    """Evaluate frozen universal Fiber-JEPA v5 on Tempo spoken composition & refusal (`paired` unseen voices)."""
    from . import tempo_request_v2 as rv2
    from . import tempo_universal_eval as tue
    from . import tempo_words as words

    t0 = time.perf_counter()
    device = torch.device(a.device)
    bundle = omni_v5.load(a.eval_tempo, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    gr = bundle.model.omni5.grounding
    ssl.load_audio()
    ssl.load_text()

    env = dict(os.environ)
    espeak_bin = "espeak-ng"
    if a.espeak_root is not None:
        espeak_bin = str(a.espeak_root / "bin" / "espeak-ng")
        lib_dir = str(a.espeak_root / "lib" / "x86_64-linux-gnu")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        data_dir = a.espeak_root / "lib" / "x86_64-linux-gnu" / "espeak-ng-data"
        if data_dir.exists():
            env["ESPEAK_DATA_PATH"] = str(data_dir)

    @torch.inference_mode()
    def encode_split(split: str):
        rows, voices = words.words(split)
        lines = [s for s, _ in rows]
        all_keys, all_toks = [], []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for v in (None, *voices):
                ks, ts = [], []
                for j in range(0, len(lines), 32):
                    part = lines[j : j + 32]
                    if v is None:
                        lm, sq = ssl.encode_text_strings(part, segs=32)
                        k, sl, tok = gr.encode_text_feats(lm, sq)
                        # Time-align 32 text tokens -> 48 positions via linear interpolation (matches WavLM-Large 48-seg timeline!)
                        tok_48 = F.interpolate(
                            F.normalize(tok, dim=-1).transpose(1, 2),
                            size=48,
                            mode="linear",
                            align_corners=False,
                        ).transpose(1, 2)
                        full_tok = torch.cat((tok_48, sl), dim=1)  # [B, 60, 512]
                    else:
                        wavs = list(pool.map(lambda s: tue._speak(s, *v, espeak_bin, env), part))
                        lens = torch.tensor([len(w) for w in wavs], dtype=torch.long)
                        padded = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
                        lm, sm, st = ssl.encode_audio_wav(padded, lens, segs=48)
                        k, sl, tok = gr.encode_audio_feats(lm, sm, st)
                        full_tok = torch.cat((F.normalize(tok, dim=-1), sl), dim=1)  # [B, 60, 512]
                    ks.append(k.float().cpu().numpy())
                    ts.append(full_tok.float().cpu().numpy())
                all_keys.append(np.concatenate(ks))
                all_toks.append(np.concatenate(ts))
        return {
            "keys": torch.from_numpy(np.stack(all_keys)),
            "tokens": torch.from_numpy(np.stack(all_toks)),
            "labels": torch.tensor([k for _, k in rows], dtype=torch.long),
        }

    tables = {}
    for sp in ("teach", "check", "paired"):
        tables[sp] = encode_split(sp)
        print(
            f"[v5-tempo] encoded {sp}: keys={tuple(tables[sp]['keys'].shape)} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    raw_paired, cal_paired, cal_check = [], [], []
    for seed in rv2.SEEDS:
        m = _fit_omni_tempo_v5_seed(tables["teach"], seed, device, steps=2000)
        cal, cl, cz = rv2.calibrate_seed(m, tables["teach"], tables["check"], device)
        pl, pz = rv2.extract(m, tables["paired"], device)
        raw_paired.append(pl)
        cal_paired.append(rv2.apply_calibration(cal, pl, pz))
        cal_check.append(rv2.apply_calibration(cal, cl, cz))
        cal_p = cal_paired[-1]
        y_p = tables["paired"]["labels"].numpy()
        pred_code = np.where(
            cal_p[..., 6] > cal_p[..., 5],
            6,
            2 * cal_p[..., :3].argmax(-1) + cal_p[..., 3:5].argmax(-1),
        )
        sp_ok = pred_code[1:] == y_p
        tx_ok = pred_code[:1] == y_p
        hold = np.isin(y_p, [1, 5])
        print(
            f"[v5-tempo] seed {seed} speech_all={100 * sp_ok.mean():.2f}% speech_missing={100 * sp_ok[:, hold].mean():.2f}% "
            f"text_all={100 * tx_ok.mean():.2f}% text_missing={100 * tx_ok[:, hold].mean():.2f}%",
            flush=True,
        )

    out = a.out or Path(f"results/multimodal/omni_v5/{a.eval_tempo.stem}_tempo_paired.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        model=np.array(a.eval_tempo.stem),
        sha256=np.array(bundle.info["sha256"]),
        raw_paired=np.stack(raw_paired).astype(np.float32),
        cal_paired=np.stack(cal_paired).astype(np.float32),
        cal_check=np.stack(cal_check).astype(np.float32),
        labels_paired=tables["paired"]["labels"].numpy(),
        labels_check=tables["check"]["labels"].numpy(),
    )
    print("Saved", out, flush=True)


@torch.inference_mode()
def do_eval_speech(a):
    """Evaluate Speech Commands v0.02 official speaker-disjoint test split (11,005 clips) via universal OmniV5."""
    from . import speech_data

    t0 = time.perf_counter()
    device = torch.device(a.device)
    bundle = omni_v5.load(a.eval_speech, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    gr = bundle.model.omni5.grounding
    ssl.load_audio()
    ssl.load_text()

    held = {}
    all_names, all_wavs, all_words = [], [], []
    with tarfile.open(a.speech_tar, mode="r|gz", bufsize=4 << 20) as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = m.name.removeprefix("./")
            if name in ("testing_list.txt", "validation_list.txt"):
                part = "test" if name.startswith("test") else "dev"
                for path in tf.extractfile(m).read().decode().splitlines():
                    held[path] = part
            elif speech_data.FILE.fullmatch(name):
                word = speech_data.FILE.fullmatch(name).group(1)
                pcm = speech_data.decode(tf.extractfile(m).read())
                all_names.append(name)
                all_wavs.append(pcm)
                all_words.append(word)

    splits_wav = {"train": [], "dev": [], "test": []}
    splits_word = {"train": [], "dev": [], "test": []}
    for name, pcm, word in zip(all_names, all_wavs, all_words, strict=True):
        part = held.get(name, "train")
        splits_wav[part].append(pcm)
        splits_word[part].append(word)

    labels = sorted(set(splits_word["test"]))
    ensure(len(labels) == 35 and len(splits_wav["test"]) == 11005, "Speech Commands split mismatch")
    lbl2id = {w: i for i, w in enumerate(labels)}

    t_lm, t_sq = ssl.encode_text_strings(labels, segs=32)
    txt_k, _, _ = gr.encode_text_feats(t_lm, t_sq)
    txt_k = txt_k.float()

    def encode_audio_list(wavs: list[np.ndarray], batch: int = 256):
        ks, lms = [], []
        w_a = F.softmax(gr.aud_layer_logits.float(), dim=0)
        for i in range(0, len(wavs), batch):
            arr = torch.from_numpy(np.stack(wavs[i : i + batch]))
            lens = torch.full((len(arr),), 16000, dtype=torch.long)
            lm, sm, st = ssl.encode_audio_wav(arr, lens, segs=48)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                k, sl, tok = gr.encode_audio_feats(lm, sm, st)
            ks.append(k.float().cpu().numpy())
            g_w = F.normalize(
                torch.einsum("l,bld->bd", w_a, F.layer_norm(lm.float(), (lm.shape[-1],))), dim=-1
            )
            # Rich universal frozen audio feature: key + slots mean + token mean/max + weighted WavLM-Large + mid phonetic mean
            mid_m = F.normalize(F.layer_norm(sm.float(), (sm.shape[-1],)).mean(1), dim=-1)
            feat = torch.cat(
                (
                    k.float(),
                    sl.float().mean(1),
                    F.normalize(tok.float().amax(1), dim=-1),
                    g_w,
                    mid_m,
                ),
                dim=1,
            )
            lms.append(feat.cpu().numpy())
        return np.concatenate(ks, 0), np.concatenate(lms, 0)

    k_test, f_test = encode_audio_list(splits_wav["test"])
    y_test = np.asarray([lbl2id[w] for w in splits_word["test"]], dtype=np.int64)
    zs_acc = 100.0 * float(((k_test @ txt_k.cpu().numpy().T).argmax(1) == y_test).mean())

    k_train, f_train = encode_audio_list(splits_wav["train"])
    y_train = np.asarray([lbl2id[w] for w in splits_word["train"]], dtype=np.int64)
    y_oh = np.eye(35, dtype=np.float64)[y_train]

    def ridge_acc(x_tr, x_te, reg=100.0):
        a_tr = x_tr.astype(np.float64)
        mu = a_tr.mean(0)
        sd = a_tr.std(0).clip(min=1e-6)
        a_tr = (a_tr - mu) / sd
        a_te = (x_te.astype(np.float64) - mu) / sd
        w = np.linalg.solve(a_tr.T @ a_tr + reg * np.eye(a_tr.shape[1]), a_tr.T @ y_oh)
        return 100.0 * float(((a_te @ w).argmax(1) == y_test).mean())

    probe_key = ridge_acc(k_train, k_test, reg=50.0)
    probe_full = ridge_acc(f_train, f_test, reg=150.0)
    res = {
        "model": a.eval_speech.stem,
        "sha256": bundle.info["sha256"],
        "n_test": len(y_test),
        "n_train": len(y_train),
        "zero_shot_acc": round(zs_acc, 2),
        "frozen_probe_key_acc": round(probe_key, 2),
        "frozen_probe_omni5_acc": round(probe_full, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out = a.out or Path("results/multimodal/omni_v5/speech_commands_test.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print("[v5-speech-commands]", json.dumps(res, indent=2), flush=True)


@torch.inference_mode()
def do_eval_grounding(a):
    """Verify SpokenCOCO 5K val + Zero-Shot Flickr8k + COCO 80-class probe from unified fiber_v5_omni.pt."""
    from . import omni_v5_fit_grounding as ofg
    from . import spoken_data

    device = torch.device(a.device)
    bundle = omni_v5.load(a.eval_grounding, device=device)
    gr = bundle.model.omni5.grounding
    raw_meta = bundle.info.get("meta", {}) if isinstance(bundle.info.get("meta"), dict) else {}
    ctf_alpha = float(raw_meta.get("ctf_alpha", 0.25))

    train_ds = ofg.OmniV5SpokenSplit(a.features, "train")
    val_ds = ofg.OmniV5SpokenSplit(a.features, "val")
    flk_ds = ofg.OmniV5SpokenSplit(a.features, "flickr", is_flickr=True)
    val_res = ofg.evaluate_retrieval_v5(
        gr,
        val_ds,
        device,
        eval_maxsim=True,
        eval_ctf=True,
        ctf_top_k=64,
        ctf_weight=ctf_alpha,
        eval_mel=True,
    )
    flk_res = ofg.evaluate_retrieval_v5(
        gr,
        flk_ds,
        device,
        eval_maxsim=True,
        eval_ctf=True,
        ctf_top_k=64,
        ctf_weight=ctf_alpha,
        eval_mel=True,
    )
    probe_res = ofg.evaluate_coco_probe_v5(
        gr, train_ds, val_ds, spoken_data.SOURCE / spoken_data.ANNOTATIONS, device
    )
    summary = {
        "model": a.eval_grounding.stem,
        "sha256": bundle.info["sha256"],
        "ctf_alpha": ctf_alpha,
        "spokencoco_val": val_res,
        "flickr8k_zero_shot": flk_res,
        "coco_80class_probe_val": probe_res,
    }
    out = a.out or Path("results/multimodal/omni_v5/unified_grounding_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("[v5-unified-grounding]", json.dumps(summary, indent=2), flush=True)


@torch.inference_mode()
def do_eval_canary(a):
    """Run 32-step twin-head wm-canary + epistemic uncertainty separation + critic monotonicity audit."""
    import h5py
    import hdf5plugin  # noqa: F401

    from . import omni_v5_fit_world as ofw
    from . import reach, robot_data

    device = torch.device(a.device)
    bundle = omni_v5.load(a.eval_canary, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    ssl.load_vision()
    omni5 = bundle.model.omni5

    tables = ofw.clean_full_train_episodes(a.data, reach.REGISTRY)
    rng = np.random.default_rng(202612)
    report = {"model": a.eval_canary.stem, "sha256": bundle.info["sha256"], "domains": {}}
    for task in robot_data.DOMAINS:
        info = tables[task]
        axes = info["axes"]
        with h5py.File(info["path"], "r") as f:
            frames, acts = [], []
            for ep_id in info["dev_eps"][:32]:
                off = int(info["offsets"][ep_id])
                L = int(info["lengths"][ep_id])
                t0 = int(rng.integers(4, L - 32))
                idxs = [
                    t0 - 4,
                    t0,
                    t0 + 4,
                    t0 + 8,
                    t0 + 12,
                    t0 + 16,
                    t0 + 20,
                    t0 + 24,
                    t0 + 28,
                    t0 + 32,
                ]
                frames.append(np.stack([f["pixels"][off + i] for i in idxs]))
                a32 = np.zeros((32, omni_v5.ACT_CHANNELS), dtype=np.float32)
                a32[:, :axes] = info["act"][off + t0 : off + t0 + 32]
                acts.append(a32.reshape(8, 4, omni_v5.ACT_CHANNELS))
        fr_t = torch.from_numpy(np.stack(frames))
        act_t = torch.from_numpy(np.stack(acts)).to(device)
        b = len(frames)
        mask = torch.zeros((b, omni_v5.ACT_CHANNELS), device=device)
        mask[:, :axes] = 1.0
        _, d_raw = ssl.encode_rgb_world(fr_t.reshape(b * 10, 224, 224, 3))
        p_all = omni5.vision_disreg.encode_patches(d_raw).reshape(b, 10, 256, -1)
        p_prev, p0, p_fut = p_all[:, 0], p_all[:, 1], p_all[:, 2:]
        vel0 = p0 - p_prev
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pr_m, pr_a, pr_b = omni5.world.rollout_twin(p0, vel0, act_t, mask)
            sh_m, sh_a, sh_b = omni5.world.rollout_twin(p0, vel0, torch.roll(act_t, 1, 0), mask)
            zr_m, _, _ = omni5.world.rollout_twin(p0, vel0, torch.zeros_like(act_t), mask)
        mse6_true = float((pr_m[:, 5].float() - p_fut[:, 5]).square().mean())
        mse6_shuf = float((sh_m[:, 5].float() - p_fut[:, 5]).square().mean())
        mse6_zero = float((zr_m[:, 5].float() - p_fut[:, 5]).square().mean())
        mse8_true = float((pr_m[:, 7].float() - p_fut[:, 7]).square().mean())
        mse8_shuf = float((sh_m[:, 7].float() - p_fut[:, 7]).square().mean())
        cos6_true = float(F.cosine_similarity(pr_m[:, 5].float(), p_fut[:, 5], dim=-1).mean())
        cos8_true = float(F.cosine_similarity(pr_m[:, 7].float(), p_fut[:, 7], dim=-1).mean())
        cos6_shuf = float(F.cosine_similarity(sh_m[:, 5].float(), p_fut[:, 5], dim=-1).mean())
        cos6_t0 = float(F.cosine_similarity(pr_m[:, 5].float(), p0, dim=-1).mean())
        u_true = float((pr_a.float() - pr_b.float()).square().mean())
        u_shuf = float((sh_a.float() - sh_b.float()).square().mean())
        dists = {}
        for lbl, pg in (
            ("d0", p0),
            ("d4", p_fut[:, 0]),
            ("d8", p_fut[:, 1]),
            ("d16", p_fut[:, 3]),
            ("d24", p_fut[:, 5]),
            ("d32", p_fut[:, 7]),
            ("neg", torch.roll(p_fut[:, 7], 1, 0)),
        ):
            d_est, r_log = omni5.critic.distance(p0, pg)
            dists[lbl] = dict(
                dist=round(float(d_est.mean()), 4),
                reach=round(float(torch.sigmoid(r_log).mean()), 4),
            )
        mono = (
            dists["d0"]["dist"]
            < dists["d4"]["dist"]
            < dists["d8"]["dist"]
            < dists["d16"]["dist"]
            < dists["d24"]["dist"]
            < dists["d32"]["dist"]
            < dists["neg"]["dist"]
        )
        report["domains"][task] = dict(
            n=b,
            mse6_true=round(mse6_true, 4),
            mse6_shuf=round(mse6_shuf, 4),
            mse6_zero=round(mse6_zero, 4),
            mse_ratio_vs_shuf_6=round(mse6_shuf / max(mse6_true, 1e-8), 2),
            mse8_true=round(mse8_true, 4),
            mse8_shuf=round(mse8_shuf, 4),
            mse_ratio_vs_shuf_8=round(mse8_shuf / max(mse8_true, 1e-8), 2),
            cos6_true=round(cos6_true, 4),
            cos8_true=round(cos8_true, 4),
            cos6_shuf=round(cos6_shuf, 4),
            time_shift_gap_vs_t0=round(cos6_true - cos6_t0, 4),
            u_true=round(u_true, 5),
            u_shuf=round(u_shuf, 5),
            canary_pass=bool(
                mse6_true < mse6_shuf and mse6_true < mse6_zero and cos6_true > cos6_shuf
            ),
            critic=dists,
            critic_monotone=bool(mono),
        )
    out = a.out or Path("results/multimodal/omni_v5/omni_v5_canary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("[v5-canary]", json.dumps(report, indent=2), flush=True)


@torch.inference_mode()
def do_eval_outside(a):
    """Strictly causal Multi-Timescale DeltaFiberMemoryV5 on all 208,747 Outside test origins."""
    from fiberjepa.online_guard import BayesianMixtureGuard, CausalRLS

    from . import audit, outside, outside_data, outside_guard

    device = torch.device(a.device)
    bundle = omni_v5.load(a.eval_outside, device=device)
    index = audit.record(outside_data.INDEX)
    collections = {
        "house": ["house"],
        "power": ["power"],
        "air": sorted(k for k in index if k.startswith("air_")),
    }
    lags = (1, 2, 4, 8, 16, 32, 63)

    def build_causal_v5_features(
        x: np.ndarray, t: np.ndarray, day: int, fiber_delta: np.ndarray | None
    ) -> np.ndarray:
        last = x[t]
        n = len(t)
        lag_list = [np.nan_to_num(x[t - lg] - last, nan=0.0) for lg in lags]
        # Strictly causal yesterday level delta + yesterday's diurnal forward slopes (t - day + h < t since day >= 24!)
        day_idx = t - day
        valid_day = (day_idx >= 0) & np.isfinite(x[np.maximum(day_idx, 0)]).all(-1)
        day_prev = x[np.maximum(day_idx, 0)]
        day_delta = np.where(valid_day[:, None], np.nan_to_num(day_prev - last, nan=0.0), 0.0)
        diurnal_slopes = []
        for h in outside.HORIZONS:
            ensure(day > h, "Causality requires day > max horizon")
            d_fut = t - day + h
            ok = valid_day & (d_fut < t) & np.isfinite(x[np.maximum(d_fut, 0)]).all(-1)
            slp = np.where(
                ok[:, None], np.nan_to_num(x[np.maximum(d_fut, 0)] - day_prev, nan=0.0), 0.0
            )
            diurnal_slopes.append(slp)
        ang_d = 2.0 * np.pi * (t % day) / float(day)
        ang_w = 2.0 * np.pi * (t % (7 * day)) / float(7 * day)
        harm = np.column_stack(
            [
                np.sin(ang_d),
                np.cos(ang_d),
                np.sin(2.0 * ang_d),
                np.cos(2.0 * ang_d),
                np.sin(ang_w),
                np.cos(ang_w),
            ]
        )
        blocks = [
            np.ones((n, 1), dtype=np.float64),
            harm,
            np.clip(last, -6.0, 6.0),
            np.clip(np.concatenate(lag_list, axis=1), -6.0, 6.0),
            np.clip(day_delta, -6.0, 6.0),
            np.clip(np.concatenate(diurnal_slopes, axis=1), -6.0, 6.0),
        ]
        if fiber_delta is not None:
            blocks.append(np.clip(fiber_delta.reshape(n, -1), -6.0, 6.0))
        return np.concatenate(blocks, axis=1).astype(np.float64)

    summary = dict(
        model=a.eval_outside.stem, sha256=bundle.info["sha256"], split="test", collections={}
    )
    for col, names in collections.items():
        day = 24 * 60 // outside_data.INTERVAL[col]
        week = 7 * day
        per_st, origins_list = {}, []
        for name in names:
            x_t = torch.from_numpy(outside_data.load(name))
            x = x_t.numpy().astype(np.float64)
            c = x.shape[1]
            bounds = outside_data.bounds(len(x))
            prefix_end = bounds["prefix"][1]
            lo, hi = bounds["test"]
            prefix_past = outside.known(x_t[:prefix_end])
            eval_origins, eval_blocks = [], []
            for first, _, q in outside.groups(x_t, "test"):
                usable = q[outside.changes(x_t, q).isfinite().all((1, 2))]
                if len(usable):
                    eval_origins.append(usable.numpy())
                    eval_blocks.append(np.full(len(usable), first, dtype=np.int64))
            origins = np.concatenate(eval_origins)
            blocks = np.concatenate(eval_blocks)
            all_complete = outside.known(x_t).numpy()
            post_prefix = all_complete[
                (all_complete >= prefix_end) & (all_complete < hi - outside.HORIZONS[-1])
            ]
            need_t = np.unique(np.concatenate([prefix_past.numpy(), post_prefix, origins]))
            f_delta, _ = outside.forecast(bundle.model, x_t, torch.from_numpy(need_t), device)
            f_delta_np = f_delta.numpy().astype(np.float64)

            def lookup(idx_arr: np.ndarray) -> np.ndarray:
                pos = np.searchsorted(need_t, idx_arr)
                ensure(np.array_equal(need_t[pos], idx_arr), "Forecast index lookup mismatch")
                return f_delta_np[pos]

            p_idx = prefix_past.numpy()
            p_phi = build_causal_v5_features(x, p_idx, day, lookup(p_idx))
            p_phi_num = build_causal_v5_features(x, p_idx, day, None)
            p_y = (
                outside.changes(x_t, prefix_past).numpy().astype(np.float64).reshape(len(p_idx), -1)
            )
            d_in, d_in_num, d_out = p_phi.shape[1], p_phi_num.shape[1], p_y.shape[1]

            # 3-timescale strictly causal RLS memory: WITH Fiber-JEPA vs exact matched NUMERIC-ONLY ablation!
            rls_slow = CausalRLS(d_in, d_out, ridge=25.0, forgetting=0.9999)
            rls_slow.update_batch(p_phi, p_y)
            rls_med = CausalRLS(d_in, d_out, ridge=30.0, forgetting=0.9985, prior_weight=rls_slow.W)
            rls_med.update_batch(p_phi[-min(1024, len(p_idx)) :], p_y[-min(1024, len(p_idx)) :])
            rls_fast = CausalRLS(d_in, d_out, ridge=35.0, forgetting=0.994, prior_weight=rls_med.W)
            rls_fast.update_batch(p_phi[-min(384, len(p_idx)) :], p_y[-min(384, len(p_idx)) :])

            num_slow = CausalRLS(d_in_num, d_out, ridge=25.0, forgetting=0.9999)
            num_slow.update_batch(p_phi_num, p_y)
            num_med = CausalRLS(
                d_in_num, d_out, ridge=30.0, forgetting=0.9985, prior_weight=num_slow.W
            )
            num_med.update_batch(p_phi_num[-min(1024, len(p_idx)) :], p_y[-min(1024, len(p_idx)) :])
            num_fast = CausalRLS(
                d_in_num, d_out, ridge=35.0, forgetting=0.994, prior_weight=num_med.W
            )
            num_fast.update_batch(p_phi_num[-min(384, len(p_idx)) :], p_y[-min(384, len(p_idx)) :])

            guards = [BayesianMixtureGuard(5, eta=0.35, share=0.008) for _ in outside.HORIZONS]
            guards_num = [BayesianMixtureGuard(4, eta=0.35, share=0.008) for _ in outside.HORIZONS]
            stream_t = post_prefix[post_prefix + outside.HORIZONS[-1] <= hi]
            stream_fb = lookup(stream_t)
            stream_phi = build_causal_v5_features(x, stream_t, day, stream_fb)
            stream_phi_num = build_causal_v5_features(x, stream_t, day, None)
            stream_y = (
                outside.changes(x_t, torch.from_numpy(stream_t))
                .numpy()
                .astype(np.float64)
                .reshape(len(stream_t), -1)
            )
            ptr = 0

            def advance(clock_t: int):
                nonlocal ptr
                s0 = ptr
                while ptr < len(stream_t) and stream_t[ptr] + outside.HORIZONS[-1] <= clock_t:
                    ptr += 1
                if ptr > s0:
                    ph, phn = stream_phi[s0:ptr], stream_phi_num[s0:ptr]
                    yy = stream_y[s0:ptr].reshape(-1, len(outside.HORIZONS), c)
                    fb = stream_fb[s0:ptr]
                    p_s = rls_slow.predict(ph).reshape(-1, len(outside.HORIZONS), c)
                    p_m = rls_med.predict(ph).reshape(-1, len(outside.HORIZONS), c)
                    p_f = rls_fast.predict(ph).reshape(-1, len(outside.HORIZONS), c)
                    n_s = num_slow.predict(phn).reshape(-1, len(outside.HORIZONS), c)
                    n_m = num_med.predict(phn).reshape(-1, len(outside.HORIZONS), c)
                    n_f = num_fast.predict(phn).reshape(-1, len(outside.HORIZONS), c)
                    zr = np.zeros_like(fb)
                    for j in range(len(ph)):
                        for h_i in range(len(outside.HORIZONS)):
                            guards[h_i].update(
                                np.stack(
                                    [zr[j, h_i], fb[j, h_i], p_s[j, h_i], p_m[j, h_i], p_f[j, h_i]]
                                ),
                                yy[j, h_i],
                            )
                            guards_num[h_i].update(
                                np.stack([zr[j, h_i], n_s[j, h_i], n_m[j, h_i], n_f[j, h_i]]),
                                yy[j, h_i],
                            )
                    rls_slow.update_batch(ph, stream_y[s0:ptr])
                    rls_med.set_prior(rls_slow.W)
                    rls_med.update_batch(ph, stream_y[s0:ptr])
                    rls_fast.set_prior(rls_med.W)
                    rls_fast.update_batch(ph, stream_y[s0:ptr])
                    num_slow.update_batch(phn, stream_y[s0:ptr])
                    num_med.set_prior(num_slow.W)
                    num_med.update_batch(phn, stream_y[s0:ptr])
                    num_fast.set_prior(num_med.W)
                    num_fast.update_batch(phn, stream_y[s0:ptr])

            q_fb = lookup(origins)
            q_phi = build_causal_v5_features(x, origins, day, q_fb)
            q_phi_num = build_causal_v5_features(x, origins, day, None)
            q_true = outside.changes(x_t, torch.from_numpy(origins)).numpy().astype(np.float64)
            sq = {
                k: np.empty((len(origins), len(outside.HORIZONS)), dtype=np.float64)
                for k in ("repeat", "frozen", "delta_v5", "numeric_only_v5")
            }
            u_blk, b_st = np.unique(blocks, return_index=True)
            b_en = np.append(b_st[1:], len(origins))
            for blk_t, i0, i1 in zip(u_blk, b_st, b_en, strict=True):
                advance(int(blk_t))
                ph, phn, fb, yy = q_phi[i0:i1], q_phi_num[i0:i1], q_fb[i0:i1], q_true[i0:i1]
                p_s = rls_slow.predict(ph).reshape(-1, len(outside.HORIZONS), c)
                p_m = rls_med.predict(ph).reshape(-1, len(outside.HORIZONS), c)
                p_f = rls_fast.predict(ph).reshape(-1, len(outside.HORIZONS), c)
                n_s = num_slow.predict(phn).reshape(-1, len(outside.HORIZONS), c)
                n_m = num_med.predict(phn).reshape(-1, len(outside.HORIZONS), c)
                n_f = num_fast.predict(phn).reshape(-1, len(outside.HORIZONS), c)
                zr = np.zeros_like(fb)
                mix = np.empty_like(fb)
                mix_num = np.empty_like(fb)
                for h_i in range(len(outside.HORIZONS)):
                    w_g = guards[h_i].weights
                    mix[:, h_i] = (
                        w_g[0] * zr[:, h_i]
                        + w_g[1] * fb[:, h_i]
                        + w_g[2] * p_s[:, h_i]
                        + w_g[3] * p_m[:, h_i]
                        + w_g[4] * p_f[:, h_i]
                    )
                    w_n = guards_num[h_i].weights
                    mix_num[:, h_i] = (
                        w_n[0] * zr[:, h_i]
                        + w_n[1] * n_s[:, h_i]
                        + w_n[2] * n_m[:, h_i]
                        + w_n[3] * n_f[:, h_i]
                    )
                sq["repeat"][i0:i1] = np.mean(yy**2, axis=-1)
                sq["frozen"][i0:i1] = np.mean((fb - yy) ** 2, axis=-1)
                sq["delta_v5"][i0:i1] = np.mean((mix - yy) ** 2, axis=-1)
                sq["numeric_only_v5"][i0:i1] = np.mean((mix_num - yy) ** 2, axis=-1)

            ref = audit.arrays(outside.FOLDER / "adaptive11_s0" / "test" / f"{name}.npz")
            ensure(
                np.array_equal(origins.astype(np.int32), ref["origin"]),
                f"Origin mismatch on {name}",
            )
            for m_idx, m_name in enumerate(outside.METHODS):
                if m_name in ("prefix", "prefix_numeric", "recent"):
                    sq[m_name] = ref["squared"][:, :, m_idx].astype(np.float64)
            origins_list.append(origins)
            for m, arr in sq.items():
                per_st.setdefault(m, []).append(arr)

        lo = outside_data.bounds(index[names[0]]["shape"][0])["test"][0]
        rmse = {
            m: {
                f"h{h}": round(float(np.mean([np.sqrt(x[:, hi].mean()) for x in lst])), 4)
                for hi, h in enumerate(outside.HORIZONS)
            }
            for m, lst in per_st.items()
        }
        paired = {
            f"delta_v5_minus_{base}_h8": outside_guard.block_bootstrap_diff(
                origins_list,
                [x[:, 2] for x in per_st["delta_v5"]],
                [x[:, 2] for x in per_st[base]],
                lo,
                week,
            )
            for base in ("frozen", "prefix", "prefix_numeric", "recent", "numeric_only_v5")
        }
        summary["collections"][col] = dict(rmse=rmse, paired_h8=paired)
        print(
            f"[v5-outside] {col:6s} h8={rmse['delta_v5']['h8']} num_only={rmse['numeric_only_v5']['h8']} "
            f"vs num_only={paired['delta_v5_minus_numeric_only_v5_h8']}",
            flush=True,
        )

    out = a.out or Path("benchmarks/multimodal/scores/outside/delta_v5_fiber_v5_omni_test.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", out, flush=True)


@torch.inference_mode()
def do_eval_wisdm(a):
    """Evaluate WISDM unseen phone `test` & zero-shot `watch` directly from unified `fiber_v5_omni.pt`."""
    from . import inertial_data, inertial_eval, streams
    from . import omni_v5_fit_sensors as ofs

    device = torch.device(a.device)
    bundle = omni_v5.load(a.eval_wisdm, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    gr = bundle.model.omni5.grounding
    sensor = bundle.model.omni5.sensor.eval()
    raw_meta = bundle.info.get("meta", {}) if isinstance(bundle.info.get("meta"), dict) else {}
    ensure(
        "sensor_mean_8ch" in raw_meta and "sensor_std_8ch" in raw_meta,
        "Missing sensor normalization stats in checkpoint meta",
    )
    mean = torch.tensor(raw_meta["sensor_mean_8ch"], device=device, dtype=torch.float32).view(
        1, 1, 8
    )
    std = torch.tensor(raw_meta["sensor_std_8ch"], device=device, dtype=torch.float32).view(1, 1, 8)

    ssl.load_text()
    prompts = [f"a person {name}" for name in inertial_data.NAMES]
    lm, sq = ssl.encode_text_strings(prompts, segs=32)
    txt_keys, _, _ = gr.encode_text_feats(lm, sq)
    txt_keys = F.normalize(txt_keys.float(), dim=-1)

    tr_ds = streams.load("wisdm", "train", root=a.joint_root, device="cpu", verify=False)
    te_ds = streams.load(
        "wisdm", "test", root=a.joint_root, device="cpu", stats=tr_ds.stats, verify=False
    )
    wa_ds = streams.load(
        "wisdm", "watch", root=a.joint_root, device="cpu", stats=tr_ds.stats, verify=False
    )

    # Fit frozen ridge probe strictly on official train split
    tr_rows = tr_ds.rows.cpu().numpy()[::16]
    tr_w, _, tr_y = inertial_eval.inputs(tr_ds, tr_rows)
    tr_embs = []
    for i in range(0, len(tr_w), 512):
        x6 = torch.from_numpy(tr_w[i : i + 512]).to(device, dtype=torch.float32)
        x8 = ofs._normalize_windows(ofs._imu_to_8ch(x6), mean, std)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            tr_embs.append(sensor(x8).float().cpu().numpy())
    emb_tr = np.concatenate(tr_embs, 0).astype(np.float64)
    r_mu = emb_tr.mean(0)
    r_sd = emb_tr.std(0).clip(min=1e-6)
    z_tr = (emb_tr - r_mu) / r_sd
    r_w = np.linalg.solve(
        z_tr.T @ z_tr + 25.0 * np.eye(z_tr.shape[1]), z_tr.T @ np.eye(18, dtype=np.float64)[tr_y]
    )

    te_res, _, _ = ofs.evaluate_wisdm_split(
        sensor, txt_keys, te_ds, mean, std, device, ridge_w=r_w, ridge_mu=r_mu, ridge_sd=r_sd
    )
    wa_res, _, _ = ofs.evaluate_wisdm_split(
        sensor, txt_keys, wa_ds, mean, std, device, ridge_w=r_w, ridge_mu=r_mu, ridge_sd=r_sd
    )
    rep = {
        "model": a.eval_wisdm.stem,
        "sha256": bundle.info["sha256"],
        "test_unseen_phone": te_res,
        "watch_unseen_device": wa_res,
    }
    out = a.out or Path("results/multimodal/omni_v5/unified_wisdm_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2) + "\n")
    print("[v5-wisdm]", json.dumps(rep, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--merge", action="store_true")
    g.add_argument("--eval-clock", type=Path)
    g.add_argument("--eval-tempo", type=Path)
    g.add_argument("--eval-speech", type=Path)
    g.add_argument("--eval-grounding", type=Path)
    g.add_argument("--eval-canary", type=Path)
    g.add_argument("--eval-outside", type=Path)
    g.add_argument("--eval-wisdm", type=Path)
    p.add_argument("--base", type=Path, default=Path("models/multimodal/fiber_v3_s0.pt"))
    p.add_argument("--world-ckpt", type=Path, default=Path("models/multimodal/fiber_v5_world.pt"))
    p.add_argument(
        "--grounding-ckpt", type=Path, default=Path("models/multimodal/fiber_v5_grounding.pt")
    )
    p.add_argument(
        "--sensor-ckpt", type=Path, default=Path("models/multimodal/fiber_v5_sensors.pt")
    )
    p.add_argument("--features", type=Path, default=Path("scratch/omni_v5_spoken"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--joint-root", type=Path, default=Path("scratch/joint"))
    p.add_argument("--speech-tar", type=Path, default=Path("sources/speech_commands_v0.02.tar.gz"))
    p.add_argument("--espeak-root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.merge:
        ensure(a.out is not None, "Pass --out for --merge")
        do_merge(a)
    elif a.eval_clock:
        do_eval_clock(a)
    elif a.eval_tempo:
        do_eval_tempo(a)
    elif a.eval_speech:
        do_eval_speech(a)
    elif a.eval_grounding:
        do_eval_grounding(a)
    elif a.eval_canary:
        do_eval_canary(a)
    elif a.eval_outside:
        do_eval_outside(a)
    elif a.eval_wisdm:
        do_eval_wisdm(a)


if __name__ == "__main__":
    main()
