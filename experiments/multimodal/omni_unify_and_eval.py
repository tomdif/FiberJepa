"""Unify trained Omni-v4 modules into ONE SINGLE UNIVERSAL CHECKPOINT (`fiber_v4_omni.pt`) and evaluate suites.

Subcommands:
  1. `--merge`: Combines `fiber_v3_s0.pt` + `fiber_v4_world.pt` (`vision_disreg`, `world`, `flow`, `critic`)
     + `fiber_v4_grounding.pt` (`grounding`) into ONE SINGLE UNIVERSAL CHECKPOINT `fiber_v4_omni.pt`
     with ONE exact SHA-256 (100% backward-compatible with v1-v3 evaluators AND full v4 Omni evaluators).
  2. `--eval-clock MODEL`: Evaluates the frozen universal `DINOv2-Reg-Base + VisionDISReg` 16x16 patches
     on Quantile Clock (`clean`, `flicker`, `flicker_noise`) against `pixel_l1`.
  3. `--eval-tempo MODEL`: Encodes Tempo (`teach`, `check`, `paired` unseen voices & unseen phrases)
     through frozen universal `OmniGrounding` (`WavLM-Base+` + `RoBERTa-Base`), fits 3-seed shared-weight
     readout strictly on `teach` + refusal calibration on `check`, and saves `paired` logits for exact
     registered `tempo_universal_eval.py --score-logits` evaluation.
  4. `--eval-speech MODEL`: Evaluates Speech Commands v0.02 official held-out `test` split (11,005 clips,
     35 words, speaker-disjoint) using frozen universal `OmniGrounding` (`WavLM-Base+` + `RoBERTa-Base`):
     BOTH zero-shot `audio_key @ text_word_key.T` AND frozen ridge linear probe fit strictly on `train`!
  5. `--eval-canary MODEL`: Runs `wm-canary` action-leverage, time-shift, effective-rank, and critic
     monotonicity audit directly on the universal 16x16 dense world model (`OmniPatchDynamics` + `OmniValueCritic`).
"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiberjepa import omni_v4, v3

from .robot_data import ensure


def do_merge(a):
    """Merge world + grounding into ONE single universal checkpoint `fiber_v4_omni.pt`."""
    base = v3.load(a.base, device="cpu")
    omni_v4.attach_omni(base.model)
    w_bundle = omni_v4.load(a.world_ckpt, device="cpu")
    g_bundle = omni_v4.load(a.grounding_ckpt, device="cpu")

    # Copy world + vision_disreg + flow + critic from world_ckpt
    base.model.omni.vision_disreg.load_state_dict(
        w_bundle.model.omni.vision_disreg.state_dict(), strict=True
    )
    base.model.omni.world.load_state_dict(w_bundle.model.omni.world.state_dict(), strict=True)
    base.model.omni.flow.load_state_dict(w_bundle.model.omni.flow.state_dict(), strict=True)
    base.model.omni.critic.load_state_dict(w_bundle.model.omni.critic.state_dict(), strict=True)
    # Copy grounding from grounding_ckpt
    base.model.omni.grounding.load_state_dict(
        g_bundle.model.omni.grounding.state_dict(), strict=True
    )

    meta = {
        "universal_checkpoint": True,
        "base_v3_sha256": base.info["sha256"],
        "world_source_sha256": w_bundle.info["sha256"],
        "grounding_source_sha256": g_bundle.info["sha256"],
        "pure_ssl_backbones": {
            "vision": omni_v4.DINOV2_ID,
            "audio": omni_v4.WAVLM_ID,
            "text": omni_v4.ROBERTA_ID,
        },
        "zero_task_ids": True,
    }
    sha = omni_v4.save(a.out, base.model, a.base, meta=meta)
    # Strict verification reload!
    chk = omni_v4.load(a.out, sha256=sha, device="cpu")
    print(
        f"MERGED ONE SINGLE UNIVERSAL CHECKPOINT: {a.out}\n"
        f"  sha256          = {sha}\n"
        f"  trainable_params= {chk.info['count']:,} (omni={chk.info['omni_params']:,})\n"
        f"  size_mb         = {a.out.stat().st_size / 1e6:.2f}",
        flush=True,
    )


@torch.inference_mode()
def do_eval_clock(a):
    """Evaluate frozen universal Fiber-JEPA v4 `DINOv2-Reg-Base + VisionDISReg` 16x16 patches on Quantile Clock."""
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
    bundle = omni_v4.load(a.eval_clock, device=device, attach_ssl=True)
    bundle.model._ssl.load_vision()
    ssl = bundle.model._ssl
    disreg = bundle.model.omni.vision_disreg

    clock_root = Path("results/multimodal/clock")
    with np.load(clock_root / "chords" / "teach.npz", allow_pickle=False) as tf:
        wrist_one, wrist_two = tf["one"][0], tf["two"][0]
    qc = clock.QuantileClock.fit(clock.fractions(wrist_one, wrist_two))
    files = sorted((clock_root / "reaches").glob("*.npz"))
    ensure(len(files) > 0, f"No clock reaches found in {clock_root / 'reaches'}")
    summary = {"model": a.eval_clock.stem, "sha256": bundle.info["sha256"]}

    for mode in ("clean", "flicker", "flicker_noise"):
        summary[mode] = {}
        for split in ("both", "arc"):
            m_idx, az = views[split]
            out = {k: ([], []) for k in ("pixel_l1", "v4_dino_sparse16", "v4_disreg_sparse16")}
            codes = []
            for idx, fpath in enumerate(files):
                with np.load(fpath, allow_pickle=False) as d:
                    raw = d["varied" if az else "fixed"][m_idx]
                    codes.append(d["codes"])
                fr = perturb(raw, mode, seed=91000 + idx * 17)
                n, t = fr.shape[:2]
                pf = fr.reshape(n, t, -1).astype(np.float64)
                out["pixel_l1"][0].append(np.abs(pf[:, 1:] - pf[:, :-1]).sum(-1))
                out["pixel_l1"][1].append(np.abs(pf[:, 2:] - pf[:, :-2]).sum(-1))

                flat = torch.from_numpy(fr).flatten(0, 1)
                d_chunks, p_chunks = [], []
                for j in range(0, len(flat), 256):
                    _, d_p = ssl.encode_rgb(flat[j : j + 256])
                    p_p = disreg.encode_patches(d_p)
                    d_chunks.append(F.normalize(d_p, dim=-1).cpu().numpy())
                    p_chunks.append(p_p.cpu().numpy())
                v_dino = np.concatenate(d_chunks, 0).reshape(n, t, 256, -1)
                v_dis = np.concatenate(p_chunks, 0).reshape(n, t, 256, -1)

                d1, d2 = sparse_chords(v_dino, top_k=32)
                out["v4_dino_sparse16"][0].append(d1)
                out["v4_dino_sparse16"][1].append(d2)

                p1, p2 = sparse_chords(v_dis, top_k=32)
                out["v4_disreg_sparse16"][0].append(p1)
                out["v4_disreg_sparse16"][1].append(p2)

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
            for k in ("v4_dino_sparse16", "v4_disreg_sparse16"):
                row[f"{k}_minus_pixel_l1"] = score.interval((hits[k] - hits["pixel_l1"]).mean(1))
            summary[mode][split] = row
            print(
                f"[clock] {mode:13s} {split:5s} "
                + " | ".join(
                    f"{k}={v['all']}% (hold={v['withheld']}%)" for k, v in row.items() if "all" in v
                ),
                flush=True,
            )

    out_path = a.out or Path("benchmarks/multimodal/scores/clock/v4_omni_clock.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved", out_path, flush=True)


class OmniTempoReadout(nn.Module):
    """Shared-weight multi-scale Conv1d + 3-query Tempo readout over frozen universal OmniGrounding."""

    def __init__(
        self, key_dim: int = 512, tok_dim: int = 512, width: int = 128, drop: float = 0.14
    ):
        super().__init__()
        self.register_buffer("center_text", torch.zeros(key_dim))
        self.register_buffer("scale_text", torch.ones(key_dim))
        self.register_buffer("center_audio", torch.zeros(key_dim))
        self.register_buffer("scale_audio", torch.ones(key_dim))
        self.summary = nn.Sequential(
            nn.Dropout(drop), nn.Linear(key_dim, 96), nn.LayerNorm(96), nn.GELU()
        )
        self.tok_proj = nn.Sequential(
            nn.Linear(tok_dim, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(0.08)
        )
        # Exact RequestV2 multi-scale temporal receptive field over the 32-seg/24-seg universal token stream!
        self.local1 = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1),
        )
        self.local2 = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=2, dilation=2),
            nn.GELU(),
            nn.Conv1d(width, width, 1),
        )
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))
        self.combine = nn.Sequential(
            nn.LayerNorm(width + 96),
            nn.Dropout(drop),
            nn.Linear(width + 96, 96),
            nn.GELU(),
            nn.LayerNorm(96),
            nn.Dropout(0.10),
        )
        self.pace = nn.Linear(96, 3)
        self.steady = nn.Linear(96, 2)
        self.stop = nn.Linear(96, 2)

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
        g = self.summary(k_norm)  # [B, 96]
        h = self.tok_proj(toks.float())  # [B, L, W]
        hc = h.transpose(1, 2)  # [B, W, L]
        h = h + 0.5 * (self.local1(hc) + self.local2(hc)).transpose(1, 2)
        attn = F.softmax(self.score(h), dim=1)  # [B, L, 3]
        pooled = torch.einsum("blw,blq->bqw", h, attn)  # [B, 3, W]
        z = self.combine(torch.cat((pooled, g[:, None, :].expand(-1, 3, -1)), dim=-1))  # [B, 3, 96]
        logits = torch.cat((self.pace(z[:, 0]), self.steady(z[:, 1]), self.stop(z[:, 2])), dim=-1)
        return logits, z, attn.transpose(1, 2)

    def encode(self, key: Tensor, slots: Tensor, is_audio: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        a_flag = bool(is_audio[0].item()) if isinstance(is_audio, Tensor) else bool(is_audio)
        return self._encode_view(key, slots, a_flag)

    def forward_text(self, key: Tensor, slots: Tensor):
        return self._encode_view(key, slots, False)

    def forward_audio(self, key: Tensor, slots: Tensor):
        return self._encode_view(key, slots, True)


def _fit_omni_tempo_seed(teach: dict, seed: int, device: torch.device, steps: int = 1600):
    from . import tempo_request_v2 as rv2

    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 884211)
    x = teach["keys"].to(device)
    t = teach["tokens"].to(device)
    y = teach["labels"].to(device)
    n_views, n_items = x.shape[:2]

    model = OmniTempoReadout(x.shape[-1], t.shape[-1], width=128, drop=0.15).to(device)
    model.calibrate(x)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.02)

    for _ in range(steps):
        idx = torch.randint(n_items, (48,), generator=gen).to(device)
        v1 = torch.randint(1, n_views, (48,), generator=gen).to(device)
        v2 = (v1 + torch.randint(1, n_views - 1, (48,), generator=gen).to(device) - 1) % (
            n_views - 1
        ) + 1
        yi = y[idx]
        xt, tt = x[0, idx], t[0, idx]
        xv1, tv1 = x[v1, idx], t[v1, idx]
        xv2, tv2 = x[v2, idx], t[v2, idx]
        lt, zt, at = model.forward_text(xt, tt)
        lv1, zv1, av1 = model.forward_audio(xv1, tv1)
        lv2, zv2, av2 = model.forward_audio(xv2, tv2)

        loss = (
            rv2._separate_task_loss(lt, yi)
            + rv2._separate_task_loss(lv1, yi)
            + 0.5 * rv2._separate_task_loss(lv2, yi)
            + 0.45 * rv2._factor_masked_align(zv1, zt, lv1, lt, yi)
            + 0.20 * F.mse_loss(zv1, zv2)
            + 0.05 * (rv2._attn_orthogonality(at) + rv2._attn_orthogonality(av1))
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    return model.eval()


def do_eval_tempo(a):
    """Evaluate frozen universal Fiber-JEPA v4 on Tempo spoken composition & refusal (paired unseen voices)."""
    from . import tempo_request_v2 as rv2
    from . import tempo_universal_eval as tue
    from . import tempo_words as words

    t0 = time.perf_counter()
    device = torch.device(a.device)
    bundle = omni_v4.load(a.eval_tempo, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    gr = bundle.model.omni.grounding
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
        all_keys, all_slots = [], []
        with ThreadPoolExecutor(max_workers=6) as pool:
            for v in (None, *voices):
                ks, sls = [], []
                for j in range(0, len(lines), 32):
                    part = lines[j : j + 32]
                    if v is None:
                        lm, sq = ssl.encode_text_strings(part, segs=24)
                        k, sl = gr.encode_text_feats(lm, sq)
                        # Extract full 24-seg temporal tokens from frozen OmniGrounding text transformer + 8 slots!
                        x_tok = gr.txt_pool.in_proj(sq + gr.txt_pos)
                        for blk in gr.txt_pool.encoder:
                            x_tok = blk(x_tok)
                        # Pad 24 -> 32 cleanly to match audio 32-seg sequence length + append 8 semantic slots = 40 tokens
                        x_pad = F.pad(x_tok, (0, 0, 0, 8))
                        full_tok = torch.cat(
                            (F.normalize(x_pad, dim=-1), sl), dim=1
                        )  # [B, 40, 512]
                    else:
                        wavs = list(pool.map(lambda s: tue._speak(s, *v, espeak_bin, env), part))
                        lens = torch.tensor([len(w) for w in wavs], dtype=torch.long)
                        padded = torch.nn.utils.rnn.pad_sequence(wavs, batch_first=True)
                        lm, sm, st = ssl.encode_audio_wav(padded, lens, segs=32)
                        k, sl = gr.encode_audio_feats(lm, sm, st)
                        alpha = torch.sigmoid(gr.aud_seq_gate)
                        a_in = (1.0 - alpha) * sm + alpha * st + gr.aud_pos
                        x_tok = gr.aud_pool.in_proj(a_in)
                        for blk in gr.aud_pool.encoder:
                            x_tok = blk(x_tok)
                        full_tok = torch.cat(
                            (F.normalize(x_tok, dim=-1), sl), dim=1
                        )  # [B, 40, 512]
                    ks.append(k.float().cpu().numpy())
                    sls.append(full_tok.float().cpu().numpy())
                all_keys.append(np.concatenate(ks))
                all_slots.append(np.concatenate(sls))
        return {
            "keys": torch.from_numpy(np.stack(all_keys)),
            "tokens": torch.from_numpy(np.stack(all_slots)),
            "labels": torch.tensor([k for _, k in rows], dtype=torch.long),
        }

    tables = {}
    for sp in ("teach", "check", "paired"):
        tables[sp] = encode_split(sp)
        print(
            f"[tempo] encoded {sp}: keys={tuple(tables[sp]['keys'].shape)} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    raw_paired, cal_paired, cal_check = [], [], []
    for seed in rv2.SEEDS:
        m = _fit_omni_tempo_seed(tables["teach"], seed, device, steps=1600)

        @torch.inference_mode()
        def extract_view(tab):
            xk = tab["keys"].to(device)
            xt = tab["tokens"].to(device)
            ls, zs = [], []
            for vi in range(len(xk)):
                l, z, _ = (
                    m.forward_text(xk[vi], xt[vi]) if vi == 0 else m.forward_audio(xk[vi], xt[vi])
                )
                ls.append(l.cpu().numpy())
                zs.append(z.cpu().numpy())
            return np.stack(ls), np.stack(zs)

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
            f"[tempo] seed {seed} speech_all={100 * sp_ok.mean():.2f}% speech_missing={100 * sp_ok[:, hold].mean():.2f}% "
            f"text_all={100 * tx_ok.mean():.2f}% text_missing={100 * tx_ok[:, hold].mean():.2f}%",
            flush=True,
        )

    out = a.out or Path(f"results/multimodal/tempo_universal/{a.eval_tempo.stem}_paired.npz")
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
    """Evaluate Speech Commands v0.02 official speaker-disjoint test split (11,005 clips) via universal OmniV4."""
    from . import speech_data

    t0 = time.perf_counter()
    device = torch.device(a.device)
    bundle = omni_v4.load(a.eval_speech, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    gr = bundle.model.omni.grounding
    ssl.load_audio()
    ssl.load_text()

    # Load all WAVs & official speaker-disjoint splits directly from speech_commands_v0.02.tar.gz
    # (testing_list.txt & validation_list.txt appear AFTER wavs inside the tar, so assign splits after!)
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
    ensure(
        len(labels) == 35 and len(splits_wav["test"]) == 11005,
        f"Speech Commands split mismatch: {len(labels)}, {len(splits_wav['test'])}",
    )
    lbl2id = {w: i for i, w in enumerate(labels)}

    # Encode 35 spoken-word text prototypes (zero-shot text templates from universal RoBERTa+OmniGrounding!)
    t_lm, t_sq = ssl.encode_text_strings(labels, segs=24)
    txt_k, _ = gr.encode_text_feats(t_lm, t_sq)
    txt_k = txt_k.float()  # [35, 512]

    def encode_audio_list(wavs: list[np.ndarray], batch: int = 256):
        ks, lms = [], []
        for i in range(0, len(wavs), batch):
            arr = torch.from_numpy(np.stack(wavs[i : i + batch]))
            lens = torch.full((len(arr),), 16000, dtype=torch.long)
            lm, sm, st = ssl.encode_audio_wav(arr, lens, segs=32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                k, sl = gr.encode_audio_feats(lm, sm, st)
            ks.append(k.float().cpu().numpy())
            # Also collect 13-layer weighted WavLM representation (from universal audio weights!)
            w = F.softmax(gr.aud_layer_logits.float(), dim=0)
            g = torch.einsum("l,bld->bd", w, lm.float())
            lms.append(
                np.concatenate(
                    [
                        k.float().cpu().numpy(),
                        sl.float().mean(1).cpu().numpy(),
                        F.normalize(g, dim=-1).cpu().numpy(),
                    ],
                    axis=1,
                )
            )
        return np.concatenate(ks, 0), np.concatenate(lms, 0)

    k_test, f_test = encode_audio_list(splits_wav["test"])
    y_test = np.asarray([lbl2id[w] for w in splits_word["test"]], dtype=np.int64)
    # 1. Zero-shot classification via universal OmniGrounding cosine similarity (ZERO Speech Commands training!)
    zs_logits = k_test @ txt_k.cpu().numpy().T
    zs_acc = 100.0 * float((zs_logits.argmax(1) == y_test).mean())

    # 2. Frozen ridge linear probe fit strictly on official train split (zero gradient fine-tuning!)
    k_train, f_train = encode_audio_list(splits_wav["train"])
    y_train = np.asarray([lbl2id[w] for w in splits_word["train"]], dtype=np.int64)
    y_oh = np.eye(35, dtype=np.float64)[y_train]

    def ridge_acc(x_tr, x_te, reg=1.0):
        a_tr = x_tr.astype(np.float64)
        mu = a_tr.mean(0)
        sd = a_tr.std(0).clip(min=1e-6)
        a_tr = (a_tr - mu) / sd
        a_te = (x_te.astype(np.float64) - mu) / sd
        w = np.linalg.solve(a_tr.T @ a_tr + reg * np.eye(a_tr.shape[1]), a_tr.T @ y_oh)
        return 100.0 * float(((a_te @ w).argmax(1) == y_test).mean())

    probe_key = ridge_acc(k_train, k_test, reg=50.0)
    probe_full = ridge_acc(f_train, f_test, reg=100.0)
    res = {
        "model": a.eval_speech.stem,
        "sha256": bundle.info["sha256"],
        "n_test": len(y_test),
        "n_train": len(y_train),
        "zero_shot_acc": round(zs_acc, 2),
        "frozen_probe_key_acc": round(probe_key, 2),
        "frozen_probe_omni_acc": round(probe_full, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out = a.out or Path("results/multimodal/omni_v4/speech_commands_test.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print("[speech-commands]", json.dumps(res, indent=2), flush=True)


@torch.inference_mode()
def do_eval_grounding(a):
    """Re-verify SpokenCOCO val (5k), Zero-Shot Flickr8k, and COCO 80-class probe from ONE unified checkpoint."""
    from . import omni_fit_grounding as ofg
    from . import spoken_data

    device = torch.device(a.device)
    bundle = omni_v4.load(a.eval_grounding, device=device)
    gr = bundle.model.omni.grounding
    train_ds = ofg.OmniSpokenSplit(a.features, "train")
    val_ds = ofg.OmniSpokenSplit(a.features, "val")
    flk_ds = ofg.OmniSpokenSplit(a.features, "flickr", is_flickr=True)
    val_res = ofg.evaluate_retrieval(gr, val_ds, device, eval_maxsim=True, eval_mel=True)
    flk_res = ofg.evaluate_retrieval(gr, flk_ds, device, eval_maxsim=True, eval_mel=True)
    probe_res = ofg.evaluate_coco_probe(
        gr, train_ds, val_ds, spoken_data.SOURCE / spoken_data.ANNOTATIONS, device
    )
    summary = {
        "model": a.eval_grounding.stem,
        "sha256": bundle.info["sha256"],
        "spokencoco_val": val_res,
        "flickr8k_zero_shot": flk_res,
        "coco_80class_probe_val": probe_res,
    }
    out = a.out or Path("results/multimodal/omni_v4/unified_grounding_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print("[unified-grounding]", json.dumps(summary, indent=2), flush=True)


@torch.inference_mode()
def do_eval_canary(a):
    """Run dense 16x16 OmniPatchDynamics wm-canary + OmniValueCritic monotonicity audit on all 4 sims."""
    import h5py
    import hdf5plugin  # noqa: F401

    from . import omni_fit_world as ofw
    from . import reach, robot_data

    device = torch.device(a.device)
    bundle = omni_v4.load(a.eval_canary, device=device, attach_ssl=True)
    ssl = bundle.model._ssl
    ssl.load_vision()
    omni = bundle.model.omni

    tables = ofw.clean_train_episodes(a.data, reach.REGISTRY)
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
                t0 = int(rng.integers(4, L - 24))
                idxs = [t0 - 4, t0, t0 + 4, t0 + 8, t0 + 12, t0 + 16, t0 + 20, t0 + 24]
                frames.append(np.stack([f["pixels"][off + i] for i in idxs]))
                a24 = np.zeros((24, omni_v4.ACT_CHANNELS), dtype=np.float32)
                a24[:, :axes] = info["act"][off + t0 : off + t0 + 24]
                acts.append(a24.reshape(6, 4, omni_v4.ACT_CHANNELS))
        fr_t = torch.from_numpy(np.stack(frames))
        act_t = torch.from_numpy(np.stack(acts)).to(device)
        b = len(frames)
        mask = torch.zeros((b, omni_v4.ACT_CHANNELS), device=device)
        mask[:, :axes] = 1.0
        _, d_raw = ssl.encode_rgb(fr_t.reshape(b * 8, 224, 224, 3))
        p_all = omni.vision_disreg.encode_patches(d_raw).reshape(b, 8, 256, -1)
        p_prev, p0, p_fut = p_all[:, 0], p_all[:, 1], p_all[:, 2:]
        vel0 = p0 - p_prev
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pr_true = omni.world.rollout(p0, vel0, act_t, mask).float()
            pr_shuf = omni.world.rollout(p0, vel0, torch.roll(act_t, 1, 0), mask).float()
            pr_zero = omni.world.rollout(p0, vel0, torch.zeros_like(act_t), mask).float()
        mse6_true = float((pr_true[:, -1] - p_fut[:, -1]).square().mean())
        mse6_shuf = float((pr_shuf[:, -1] - p_fut[:, -1]).square().mean())
        mse6_zero = float((pr_zero[:, -1] - p_fut[:, -1]).square().mean())
        cos6_true = float(F.cosine_similarity(pr_true[:, -1], p_fut[:, -1], dim=-1).mean())
        cos6_shuf = float(F.cosine_similarity(pr_shuf[:, -1], p_fut[:, -1], dim=-1).mean())
        cos6_t0 = float(F.cosine_similarity(pr_true[:, -1], p0, dim=-1).mean())
        # Critic monotonicity across offsets d in {0, 4, 8, 16, 24, neg}
        dists = {}
        for lbl, pg in (
            ("d0", p0),
            ("d4", p_fut[:, 0]),
            ("d8", p_fut[:, 1]),
            ("d16", p_fut[:, 3]),
            ("d24", p_fut[:, 5]),
            ("neg", torch.roll(p_fut[:, 5], 1, 0)),
        ):
            d_est, r_log = omni.critic.distance(p0, pg)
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
            < dists["neg"]["dist"]
        )
        report["domains"][task] = dict(
            n=b,
            mse6_true=round(mse6_true, 4),
            mse6_shuf=round(mse6_shuf, 4),
            mse6_zero=round(mse6_zero, 4),
            mse_ratio_vs_shuf=round(mse6_shuf / max(mse6_true, 1e-8), 2),
            cos6_true=round(cos6_true, 4),
            cos6_shuf=round(cos6_shuf, 4),
            time_shift_gap_vs_t0=round(cos6_true - cos6_t0, 4),
            canary_pass=bool(
                mse6_true < mse6_shuf and mse6_true < mse6_zero and cos6_true > cos6_shuf
            ),
            critic=dists,
            critic_monotone=bool(mono),
        )
    out = a.out or Path("results/multimodal/omni_v4/omni_canary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("[omni-canary]", json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--merge", action="store_true")
    g.add_argument("--eval-clock", type=Path)
    g.add_argument("--eval-tempo", type=Path)
    g.add_argument("--eval-speech", type=Path)
    g.add_argument("--eval-grounding", type=Path)
    g.add_argument("--eval-canary", type=Path)
    p.add_argument("--base", type=Path, default=Path("models/multimodal/fiber_v3_s0.pt"))
    p.add_argument("--world-ckpt", type=Path, default=Path("models/multimodal/fiber_v4_world.pt"))
    p.add_argument(
        "--grounding-ckpt", type=Path, default=Path("models/multimodal/fiber_v4_grounding.pt")
    )
    p.add_argument("--features", type=Path, default=Path("scratch/omni_spoken"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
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


if __name__ == "__main__":
    main()
