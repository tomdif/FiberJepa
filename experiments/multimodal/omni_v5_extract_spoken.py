"""Stream-extract pure-SSL Large features (DINOv2-Reg-L, WavLM-L, RoBERTa-L) for SpokenCOCO & Flickr8k.

100% pure self-supervised perceptual front-ends (ZERO CLIP, ZERO vision-text, ZERO caption/COCO/ASR
label pretraining). Exact 1-to-1 row alignment verified against frozen SpokenCOCO & Flickr8k indices.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import tarfile
import time
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fiberjepa import omni_v5

from . import flickr_data, spoken_data
from .robot_data import ensure


def _decode_rgb_224(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        im = im.crop((left, top, left + s, top + s)).resize((224, 224), Image.Resampling.BICUBIC)
        return np.asarray(im, dtype=np.uint8)


def _decode_wav_16k(raw_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
        ensure(
            wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2,
            "WAV fmt",
        )
        pcm = (
            np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        )
    return pcm


def _open_fp16(path: Path, shape: tuple[int, ...]) -> np.memmap:
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)


def extract_spoken_vision(
    ssl: omni_v5.PureSSLLargeBackbones, source: Path, out: Path, parts: dict, batch: int
):
    t0 = time.perf_counter()
    needed: dict[str, tuple[str, int]] = {}
    cls_mm, p8_mm = {}, {}
    for split, group in parts.items():
        n = len(group)
        cls_mm[split] = _open_fp16(out / split / "vis_cls4.npy", (n, 4, 1024))
        p8_mm[split] = _open_fp16(out / split / "vis_p8.npy", (n, 64, 1024))
        for i, row in enumerate(group):
            needed[row["image"]] = (split, i)
    done = 0
    total = len(needed)
    buf_meta: list[tuple[str, int]] = []
    buf_raw: list[bytes] = []

    def flush(pool: ThreadPoolExecutor):
        nonlocal done
        if not buf_raw:
            return
        imgs = list(pool.map(_decode_rgb_224, buf_raw))
        arr = torch.from_numpy(np.stack(imgs))
        cls4, p8 = ssl.encode_rgb_multilayer(arr)
        cls_np = cls4.cpu().numpy().astype(np.float16)
        p8_np = p8.cpu().numpy().astype(np.float16)
        for j, (sp, idx) in enumerate(buf_meta):
            cls_mm[sp][idx] = cls_np[j]
            p8_mm[sp][idx] = p8_np[j]
        done += len(buf_raw)
        buf_meta.clear()
        buf_raw.clear()
        if done % 20000 < batch or done == total:
            dt = time.perf_counter() - t0
            print(f"[v5-vision] {done}/{total} ({done / dt:.0f} img/s, {dt:.1f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=12) as pool:
        for zname in ("train2014.zip", "val2014.zip"):
            with zipfile.ZipFile(source / zname) as zf:
                for info in zf.infolist():
                    target = needed.pop(info.filename, None)
                    if target is None:
                        continue
                    buf_meta.append(target)
                    buf_raw.append(zf.read(info))
                    if len(buf_raw) >= batch:
                        flush(pool)
        flush(pool)
    ensure(not needed, f"Missing {len(needed)} COCO images")
    for mm in (*cls_mm.values(), *p8_mm.values()):
        mm.flush()
    print(f"[v5-vision] DONE {total} COCO images in {time.perf_counter() - t0:.1f}s", flush=True)


def extract_spoken_text(
    ssl: omni_v5.PureSSLLargeBackbones,
    out: Path,
    parts: dict,
    originals: dict,
    batch: int,
):
    t0 = time.perf_counter()
    recordings: dict[str, tuple[str, int]] = {}
    for split, group in parts.items():
        texts, owners = [], []
        for i, row in enumerate(group):
            ix = spoken_data.image_id(row["image"])
            for c in row["captions"]:
                key, _, phrase = spoken_data.join(c, ix, originals)
                recordings[key] = (split, len(texts))
                texts.append(phrase)
                owners.append(i)
        with np.load(spoken_data.ROOT / split / "links.npz", allow_pickle=False) as lk:
            ensure(
                np.array_equal(lk["owner"], np.asarray(owners, dtype=np.int32)),
                f"{split} owner mismatch",
            )
        n = len(texts)
        lm_mm = _open_fp16(out / split / "txt_layers.npy", (n, 25, 1024))
        sq_mm = _open_fp16(out / split / "txt_seq.npy", (n, 32, 1024))
        uniq_texts, inv = np.unique(np.asarray(texts, dtype=object), return_inverse=True)
        u_lm = np.empty((len(uniq_texts), 25, 1024), dtype=np.float16)
        u_sq = np.empty((len(uniq_texts), 32, 1024), dtype=np.float16)
        for j in range(0, len(uniq_texts), batch):
            chunk = [str(s) for s in uniq_texts[j : j + batch]]
            lm, sq = ssl.encode_text_strings(chunk, segs=32)
            u_lm[j : j + len(chunk)] = lm.cpu().numpy().astype(np.float16)
            u_sq[j : j + len(chunk)] = sq.cpu().numpy().astype(np.float16)
        for j in range(0, n, 16384):
            sl = inv[j : j + 16384]
            lm_mm[j : j + len(sl)] = u_lm[sl]
            sq_mm[j : j + len(sl)] = u_sq[sl]
        lm_mm.flush()
        sq_mm.flush()
        print(
            f"[v5-text] {split}: {n} captions ({len(uniq_texts)} unique) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    return recordings


def extract_spoken_audio(
    ssl: omni_v5.PureSSLLargeBackbones,
    source: Path,
    out: Path,
    recordings: dict[str, tuple[str, int]],
    batch: int,
):
    t0 = time.perf_counter()
    counts: dict[str, int] = {}
    for sp, idx in recordings.values():
        counts[sp] = max(counts.get(sp, 0), idx + 1)
    lm_mm, mid_mm, top_mm = {}, {}, {}
    for sp, n in counts.items():
        lm_mm[sp] = _open_fp16(out / sp / "aud_layers.npy", (n, 25, 1024))
        mid_mm[sp] = _open_fp16(out / sp / "aud_mid.npy", (n, 48, 1024))
        top_mm[sp] = _open_fp16(out / sp / "aud_top.npy", (n, 48, 1024))

    total = len(recordings)
    done = 0
    bucket_size = batch * 4
    buf: list[tuple[str, int, np.ndarray]] = []
    max_samples = 16000 * 12

    def flush():
        nonlocal done
        if not buf:
            return
        buf.sort(key=lambda item: len(item[2]))
        j = 0
        while j < len(buf):
            # Length-adaptive microbatching prevents OOM on 8-12s utterances while keeping short clips fast!
            probe_len = min(max(len(buf[min(j + batch - 1, len(buf) - 1)][2]), 400), max_samples)
            cur_bs = 16 if probe_len > 16000 * 7 else (32 if probe_len > 16000 * 4 else batch)
            sub = buf[j : j + cur_bs]
            j += len(sub)
            lens = [min(max(len(x[2]), 400), max_samples) for x in sub]
            ml = max(lens)
            wav_t = torch.zeros((len(sub), ml), dtype=torch.float32)
            for k, (_, _, pcm) in enumerate(sub):
                l = min(len(pcm), ml)
                if l > 0:
                    wav_t[k, :l] = torch.from_numpy(pcm[:l])
            lm, sm, st = ssl.encode_audio_wav(wav_t, torch.tensor(lens, dtype=torch.long), segs=48)
            lm_np = lm.cpu().numpy().astype(np.float16)
            sm_np = sm.cpu().numpy().astype(np.float16)
            st_np = st.cpu().numpy().astype(np.float16)
            for k, (sp, idx, _) in enumerate(sub):
                lm_mm[sp][idx] = lm_np[k]
                mid_mm[sp][idx] = sm_np[k]
                top_mm[sp][idx] = st_np[k]
        done += len(buf)
        buf.clear()
        if done % 25000 < bucket_size or done == total:
            dt = time.perf_counter() - t0
            print(f"[v5-audio] {done}/{total} ({done / dt:.0f} utt/s, {dt:.1f}s)", flush=True)

    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        print(f"[v5-audio] Streaming SpokenCOCO.tar.gz via {gz_bin} -dc", flush=True)
        proc = subprocess.Popen(
            [gz_bin, "-dc", str(source / spoken_data.AUDIO)],
            stdout=subprocess.PIPE,
            bufsize=4 << 20,
        )
        stream_ctx = tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=4 << 20)
    else:
        proc = None
        stream_ctx = tarfile.open(source / spoken_data.AUDIO, "r|gz", bufsize=4 << 20)

    try:
        with stream_ctx as tf:
            for member in tf:
                if not member.name.endswith(".wav"):
                    continue
                idx_wav = member.name.find("wavs/")
                if idx_wav < 0:
                    continue
                key = member.name[idx_wav:]
                target = recordings.pop(key, None)
                if target is None:
                    continue
                buf.append((target[0], target[1], _decode_wav_16k(tf.extractfile(member).read())))
                if len(buf) >= bucket_size:
                    flush()
            flush()
    finally:
        if proc is not None:
            if proc.stdout:
                proc.stdout.close()
            proc.wait()
    ensure(not recordings, f"Missing {len(recordings)} SpokenCOCO WAVs")
    for mm in (*lm_mm.values(), *mid_mm.values(), *top_mm.values()):
        mm.flush()
    print(f"[v5-audio] DONE {total} SpokenCOCO WAVs in {time.perf_counter() - t0:.1f}s", flush=True)


def extract_flickr(ssl: omni_v5.PureSSLLargeBackbones, source: Path, out: Path, batch: int):
    t0 = time.perf_counter()
    fdir = out / "flickr"
    fdir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source / flickr_data.TEXT) as z:
        images = z.read("Flickr_8k.testImages.txt").decode().split()
        ensure(len(images) == 1000, "Flickr test image count")
        rows = z.read("Flickr8k.token.txt").decode().splitlines()
        wanted = set(images)
        found = {}
        for row in rows:
            name, rest = row.split("#", 1)
            if name not in wanted:
                continue
            num, txt = rest.split("\t", 1)
            found[(name, int(num))] = flickr_data.normalize(txt)
        ordered = [(name, i) for name in images for i in range(5)]
        texts = [found[k] for k in ordered]

    with zipfile.ZipFile(source / flickr_data.PICTURES) as zf:
        raw_imgs = [_decode_rgb_224(zf.read("Flicker8k_Dataset/" + img)) for img in images]
    cls_mm = _open_fp16(fdir / "vis_cls4.npy", (len(images), 4, 1024))
    p8_mm = _open_fp16(fdir / "vis_p8.npy", (len(images), 64, 1024))
    for j in range(0, len(images), batch):
        arr = torch.from_numpy(np.stack(raw_imgs[j : j + batch]))
        cls4, p8 = ssl.encode_rgb_multilayer(arr)
        cls_mm[j : j + len(arr)] = cls4.cpu().numpy().astype(np.float16)
        p8_mm[j : j + len(arr)] = p8.cpu().numpy().astype(np.float16)
    cls_mm.flush()
    p8_mm.flush()

    t_lm = _open_fp16(fdir / "txt_layers.npy", (len(texts), 25, 1024))
    t_sq = _open_fp16(fdir / "txt_seq.npy", (len(texts), 32, 1024))
    for j in range(0, len(texts), batch):
        chunk = texts[j : j + batch]
        lm, sq = ssl.encode_text_strings(chunk, segs=32)
        t_lm[j : j + len(chunk)] = lm.cpu().numpy().astype(np.float16)
        t_sq[j : j + len(chunk)] = sq.cpu().numpy().astype(np.float16)
    t_lm.flush()
    t_sq.flush()

    info = flickr_data.mapping(source / flickr_data.RECORDINGS)
    files, _ = flickr_data.links(info, ordered)
    needed = {"flickr_audio/wavs/" + f: i for i, f in enumerate(files)}
    a_lm = _open_fp16(fdir / "aud_layers.npy", (len(files), 25, 1024))
    a_mid = _open_fp16(fdir / "aud_mid.npy", (len(files), 48, 1024))
    a_top = _open_fp16(fdir / "aud_top.npy", (len(files), 48, 1024))
    buf: list[tuple[int, np.ndarray]] = []
    with tarfile.open(source / flickr_data.RECORDINGS, "r|gz", bufsize=4 << 20) as tf:
        for m in tf:
            idx = needed.pop(m.name, None)
            if idx is None:
                continue
            buf.append((idx, _decode_wav_16k(tf.extractfile(m).read())))
    ensure(not needed, f"Missing {len(needed)} Flickr WAVs")
    buf.sort(key=lambda item: len(item[1]))
    for j in range(0, len(buf), batch):
        sub = buf[j : j + batch]
        lens = [max(len(x[1]), 400) for x in sub]
        ml = max(lens)
        wav_t = torch.zeros((len(sub), ml), dtype=torch.float32)
        for k, (_, pcm) in enumerate(sub):
            wav_t[k, : len(pcm)] = torch.from_numpy(pcm)
        lm, sm, st = ssl.encode_audio_wav(wav_t, torch.tensor(lens, dtype=torch.long), segs=48)
        lm_np = lm.cpu().numpy().astype(np.float16)
        sm_np = sm.cpu().numpy().astype(np.float16)
        st_np = st.cpu().numpy().astype(np.float16)
        for k, (idx, _) in enumerate(sub):
            a_lm[idx] = lm_np[k]
            a_mid[idx] = sm_np[k]
            a_top[idx] = st_np[k]
    a_lm.flush()
    a_mid.flush()
    a_top.flush()
    print(
        f"[v5-flickr] DONE 1000 imgs + 5000 captions/WAVs in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spoken-source", type=Path, default=spoken_data.SOURCE)
    p.add_argument("--flickr-source", type=Path, default=flickr_data.SOURCE)
    p.add_argument("--out", type=Path, default=Path("scratch/omni_v5_spoken"))
    p.add_argument("--vis-batch", type=int, default=192)
    p.add_argument("--txt-batch", type=int, default=384)
    p.add_argument("--aud-batch", type=int, default=64)
    p.add_argument("--skip-flickr", action="store_true")
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--skip-text", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    t_all = time.perf_counter()
    ssl = omni_v5.PureSSLLargeBackbones().to(a.device)
    parts = spoken_data.partition(spoken_data.catalog(a.spoken_source / spoken_data.AUDIO))
    originals = spoken_data.descriptions(a.spoken_source / spoken_data.ANNOTATIONS)

    if not a.skip_flickr:
        extract_flickr(ssl, a.flickr_source, a.out, batch=min(48, a.aud_batch))
        ssl._vision = None
        ssl._audio = None
        ssl._text = None
        ssl._tokenizer = None
        torch.cuda.empty_cache()

    if not a.skip_vision:
        extract_spoken_vision(ssl, a.spoken_source, a.out, parts, batch=a.vis_batch)
        ssl._vision = None
        torch.cuda.empty_cache()

    if not a.skip_text:
        recordings = extract_spoken_text(ssl, a.out, parts, originals, batch=a.txt_batch)
        ssl._text = None
        ssl._tokenizer = None
        torch.cuda.empty_cache()
    else:
        recordings = {}
        for split, group in parts.items():
            idx_c = 0
            for i, row in enumerate(group):
                ix = spoken_data.image_id(row["image"])
                for c in row["captions"]:
                    key, _, _ = spoken_data.join(c, ix, originals)
                    recordings[key] = (split, idx_c)
                    idx_c += 1

    extract_spoken_audio(ssl, a.spoken_source, a.out, recordings, batch=a.aud_batch)

    meta = {
        "dinov2_id": omni_v5.DINOV2_L_ID,
        "wavlm_id": omni_v5.WAVLM_L_ID,
        "roberta_id": omni_v5.ROBERTA_L_ID,
        "splits": {sp: len(parts[sp]) for sp in parts},
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("ALL V5 LARGE EXTRACTIONS COMPLETE:", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
