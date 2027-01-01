"""Train Universal Fiber-JEPA v4 OmniGrounding (Vision-Speech-Text) STRICTLY on SpokenCOCO `train`.

Plays 100% strictly by the rules:
  - Trains ONLY on SpokenCOCO `train` (117,263 images, 587,064 spoken triplets).
  - ZERO access to `dev`, `val`, or `flickr` during gradient updates (`dev` is used strictly for
    checkpoint selection; `val` and zero-shot `flickr` are evaluated strictly after training).
  - Pure self-supervised perceptual front-ends (DINOv2-Reg-Base, WavLM-Base+, RoBERTa-Base) —
    ALL cross-modal alignment is learned from scratch on SpokenCOCO `train`.
  - Objectives:
      1. Symmetric InfoNCE across all 3 pairs (rgb<->text, rgb<->audio, audio<->text) at B=1024.
      2. SigLIP-2 multi-positive sigmoid contrastive loss (handles duplicate semantics cleanly).
      3. Symmetric M=8 slot MaxSim late-interaction contrastive loss across all 3 pairs.
      4. Online text->audio triplet self-distillation (KL on in-batch visual similarity distribution
         + cosine alignment z_audio <-> stopgrad(z_text)) transferring sharp lexical boundaries to speech.
      5. Universal 2-to-1 OmniFusion loss (`both_to_rgb`, `both_to_audio`, `both_to_text`).
      6. Paired MelToOmniAudio distillation (64x64 log-mel -> WavLM key & slots) for legacy compatibility.
      7. LeJEPA SIGReg isotropic Gaussian regularizer preventing dimensional collapse.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiberjepa import omni_v4, v3

from . import flickr_data, object_probe, spoken, spoken_data, spoken_eval
from .robot_data import ensure


def sigreg_loss(z: Tensor, num_proj: int = 32) -> Tensor:
    x = z.float()
    x = (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True).clamp_min(1e-4))
    u = F.normalize(torch.randn(x.shape[-1], num_proj, device=x.device), dim=0)
    proj = x @ u
    t = torch.tensor([0.5, 1.0, 2.0, 3.0], device=x.device).view(1, 1, -1)
    ang = proj.unsqueeze(-1) * t
    target = torch.exp(-0.5 * t.squeeze(0).square())
    return ((ang.cos().mean(0) - target).square() + ang.sin().mean(0).square()).mean()


def symmetric_infonce(q: Tensor, k: Tensor, scale: Tensor) -> Tensor:
    logits = (q @ k.T) * scale
    labels = torch.arange(len(q), device=q.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def multipos_image_caption_infonce(kv: Tensor, kc1: Tensor, kc2: Tensor, scale: Tensor) -> Tensor:
    """Multi-positive symmetric InfoNCE: B unique images <-> 2B paired captions (2 distinct captions/image)."""
    b = len(kv)
    kc = torch.cat((kc1, kc2), dim=0)  # [2B, D]
    logits = (kv @ kc.T) * scale  # [B, 2B]
    # Caption -> Image: 2B queries against B distinct images
    lbl_c2v = torch.arange(b, device=kv.device).repeat(2)
    l_c2v = F.cross_entropy(logits.T, lbl_c2v)
    # Image -> Multi-Positive Captions: KL to uniform [0.5, 0.5] over BOTH true captions (never false negative!)
    log_p = F.log_softmax(logits, dim=-1)
    idx = torch.arange(b, device=kv.device)
    l_v2c = -0.5 * (log_p[idx, idx] + log_p[idx, idx + b]).mean()
    return 0.5 * (l_c2v + l_v2c)


def multipos_siglip2(kv: Tensor, kc1: Tensor, kc2: Tensor, scale: Tensor, bias: Tensor) -> Tensor:
    """SigLIP-2 multi-positive sigmoid loss for B images <-> 2B paired captions."""
    b = len(kv)
    kc = torch.cat((kc1, kc2), dim=0)
    logits = (kv @ kc.T) * scale + bias  # [B, 2B]
    eye = torch.eye(b, device=kv.device, dtype=logits.dtype)
    pos = torch.cat((eye, eye), dim=1)  # [B, 2B]
    targets = 2.0 * pos - 1.0
    return -F.logsigmoid(targets * logits).sum() / (2.0 * b)


def siglip2_loss(q: Tensor, k: Tensor, scale: Tensor, bias: Tensor) -> Tensor:
    logits = (q @ k.T) * scale + bias
    n = len(q)
    targets = 2.0 * torch.eye(n, device=q.device, dtype=logits.dtype) - 1.0
    return -F.logsigmoid(targets * logits).sum() / n


def maxsim_infonce(q_slots: Tensor, k_slots: Tensor, scale: Tensor) -> Tensor:
    sim = omni_v4.OmniGrounding.maxsim_matrix(q_slots, k_slots) * scale
    labels = torch.arange(len(q_slots), device=q_slots.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))


class OmniSpokenSplit:
    """Memory-mapped access to pre-extracted pure-SSL SpokenCOCO or Flickr8k features."""

    def __init__(self, root: Path, split: str, *, is_flickr: bool = False):
        self.split = split
        self.is_flickr = is_flickr
        d = root / ("flickr" if is_flickr else split)
        self.vis_cls = np.load(d / "vis_cls.npy", mmap_mode="r")
        self.vis_p8 = np.load(d / "vis_p8.npy", mmap_mode="r")
        self.txt_layers = np.load(d / "txt_layers.npy", mmap_mode="r")
        self.txt_seq = np.load(d / "txt_seq.npy", mmap_mode="r")
        self.aud_layers = np.load(d / "aud_layers.npy", mmap_mode="r")
        self.aud_mid = np.load(d / "aud_mid.npy", mmap_mode="r")
        self.aud_top = np.load(d / "aud_top.npy", mmap_mode="r")
        if is_flickr:
            self.owner = np.load(flickr_data.ROOT / "owner.npy")
            self.shared = np.load(flickr_data.ROOT / "shared.npy")
            self.phrase = spoken.labels(np.load(flickr_data.ROOT / "text.npy", mmap_mode="r"))
            self.mel = np.load(flickr_data.ROOT / "audio.npy", mmap_mode="r")
        else:
            with np.load(spoken_data.ROOT / split / "links.npz", allow_pickle=False) as lk:
                self.owner = lk["owner"]
                self.shared = lk["shared"]
                self.image_ids = lk["image"]
            self.phrase = spoken.labels(
                np.load(spoken_data.ROOT / split / "text.npy", mmap_mode="r")
            )
            self.mel = np.load(spoken_data.ROOT / split / "audio.npy", mmap_mode="r")
        ensure(len(self.vis_cls) == int(self.owner.max()) + 1, f"{split} image count mismatch")
        ensure(
            len(self.aud_layers) == len(self.owner) == len(self.txt_layers), f"{split} row mismatch"
        )
        # Build per-image list of caption indices for fast distinct-image sampling
        order = np.argsort(self.owner, kind="stable")
        _, first, counts = np.unique(self.owner[order], return_index=True, return_counts=True)
        self.img_first = first
        self.img_counts = counts
        self.n_images = len(self.vis_cls)
        self.n_caps = len(self.owner)


@torch.inference_mode()
def evaluate_retrieval(
    grounding: omni_v4.OmniGrounding,
    ds: OmniSpokenSplit,
    device: torch.device,
    *,
    batch: int = 512,
    block: int = 512,
    eval_maxsim: bool = True,
    eval_mel: bool = False,
) -> dict:
    """Exact full-gallery retrieval matching spoken_eval.py (exact tie credit + swap controls)."""
    grounding.eval()
    n_img = ds.n_images
    n_cap = ds.n_caps
    alt = spoken_eval.replacement(ds.owner, ds.phrase)

    # 1. Encode all unique images
    v_keys, v_slots = [], []
    for i in range(0, n_img, batch):
        cls = torch.from_numpy(np.array(ds.vis_cls[i : i + batch])).to(device, dtype=torch.float32)
        p8 = torch.from_numpy(np.array(ds.vis_p8[i : i + batch])).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            k, sl = grounding.encode_vision_feats(cls, p8)
        v_keys.append(k.float())
        v_slots.append(sl.float())
    img_k = torch.cat(v_keys, 0)  # [N_img, 512]
    img_sl = torch.cat(v_slots, 0)  # [N_img, M, 512]

    # 2. Encode all captions (text) — unique phrases first for exact bitwise ties!
    first_t, inv_t = spoken_eval.first_index(ds.phrase)
    t_keys, t_slots = [], []
    for i in range(0, len(first_t), batch):
        idx = first_t[i : i + batch]
        lm = torch.from_numpy(np.array(ds.txt_layers[idx])).to(device, dtype=torch.float32)
        sq = torch.from_numpy(np.array(ds.txt_seq[idx])).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            k, sl = grounding.encode_text_feats(lm, sq)
        t_keys.append(k.float())
        t_slots.append(sl.float())
    inv_t_t = torch.as_tensor(inv_t, dtype=torch.long, device=device)
    txt_k = torch.cat(t_keys, 0).index_select(0, inv_t_t)
    txt_sl = torch.cat(t_slots, 0).index_select(0, inv_t_t)

    # 3. Encode all spoken recordings (WavLM-Base+)
    a_keys, a_slots, m_keys = [], [], []
    for i in range(0, n_cap, batch):
        lm = torch.from_numpy(np.array(ds.aud_layers[i : i + batch])).to(
            device, dtype=torch.float32
        )
        sm = torch.from_numpy(np.array(ds.aud_mid[i : i + batch])).to(device, dtype=torch.float32)
        st = torch.from_numpy(np.array(ds.aud_top[i : i + batch])).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            k, sl = grounding.encode_audio_feats(lm, sm, st)
            if eval_mel:
                mel = torch.from_numpy(np.array(ds.mel[i : i + batch])).to(device)
                km, _ = grounding.mel_enc(mel)
                m_keys.append(km.float())
        a_keys.append(k.float())
        a_slots.append(sl.float())
    aud_k = torch.cat(a_keys, 0)
    aud_sl = torch.cat(a_slots, 0)
    mel_k = torch.cat(m_keys, 0) if eval_mel else None

    # 4. Joint 2-to-1 fusion queries (both_to_rgb, both_to_audio, both_to_text)
    owner_t = torch.as_tensor(ds.owner, dtype=torch.long, device=device)
    alt_t = torch.as_tensor(alt, dtype=torch.long, device=device)
    both_to_rgb, wrong_aud_to_rgb, wrong_txt_to_rgb = [], [], []
    both_to_aud, both_to_txt = [], []
    for i in range(0, n_cap, batch):
        slc = slice(i, min(i + batch, n_cap))
        ak, asl = aud_k[slc], aud_sl[slc]
        tk, tsl = txt_k[slc], txt_sl[slc]
        vk, vsl = img_k[owner_t[slc]], img_sl[owner_t[slc]]
        a_alt_k, a_alt_sl = aud_k[alt_t[slc]], aud_sl[alt_t[slc]]
        t_alt_k, t_alt_sl = txt_k[alt_t[slc]], txt_sl[alt_t[slc]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            both_to_rgb.append(
                grounding.fuse_modalities({"audio": (ak, asl), "text": (tk, tsl)}, "rgb").float()
            )
            wrong_aud_to_rgb.append(
                grounding.fuse_modalities(
                    {"audio": (a_alt_k, a_alt_sl), "text": (tk, tsl)}, "rgb"
                ).float()
            )
            wrong_txt_to_rgb.append(
                grounding.fuse_modalities(
                    {"audio": (ak, asl), "text": (t_alt_k, t_alt_sl)}, "rgb"
                ).float()
            )
            both_to_aud.append(
                grounding.fuse_modalities({"rgb": (vk, vsl), "text": (tk, tsl)}, "audio").float()
            )
            both_to_txt.append(
                grounding.fuse_modalities({"rgb": (vk, vsl), "audio": (ak, asl)}, "text").float()
            )

    def score_pair(q: Tensor, g: Tensor, q_lbl: np.ndarray, g_lbl: np.ndarray) -> dict:
        order = spoken_eval.gallery(q, g, q_lbl, g_lbl, block)
        h = spoken_eval.hits(order).mean(0)
        return dict(
            r1=round(100.0 * float(h[0]), 2),
            r5=round(100.0 * float(h[1]), 2),
            r10=round(100.0 * float(h[2]), 2),
        )

    img_lbl = np.arange(n_img, dtype=np.int32)
    res = {
        "single_vec": {
            "audio_to_rgb": score_pair(aud_k, img_k, ds.owner, img_lbl),
            "rgb_to_audio": score_pair(img_k, aud_k, img_lbl, ds.owner),
            "text_to_rgb": score_pair(txt_k, img_k, ds.owner, img_lbl),
            "rgb_to_text": score_pair(img_k, txt_k, img_lbl, ds.owner),
            "audio_to_text": score_pair(aud_k, txt_k, ds.phrase, ds.phrase),
            "text_to_audio": score_pair(txt_k, aud_k, ds.phrase, ds.phrase),
            "both_to_rgb": score_pair(torch.cat(both_to_rgb, 0), img_k, ds.owner, img_lbl),
            "wrong_audio_to_rgb": score_pair(
                torch.cat(wrong_aud_to_rgb, 0), img_k, ds.owner, img_lbl
            ),
            "wrong_text_to_rgb": score_pair(
                torch.cat(wrong_txt_to_rgb, 0), img_k, ds.owner, img_lbl
            ),
            "both_to_audio": score_pair(torch.cat(both_to_aud, 0), aud_k, ds.phrase, ds.phrase),
            "both_to_text": score_pair(torch.cat(both_to_txt, 0), txt_k, ds.phrase, ds.phrase),
        }
    }
    if eval_mel and mel_k is not None:
        res["mel_fallback"] = {
            "audio_to_rgb": score_pair(mel_k, img_k, ds.owner, img_lbl),
            "rgb_to_audio": score_pair(img_k, mel_k, img_lbl, ds.owner),
            "audio_to_text": score_pair(mel_k, txt_k, ds.phrase, ds.phrase),
        }

    # Optional blended single-vec + MaxSim evaluation (0.6 * cos + 0.4 * maxsim) on image<->cap tasks
    if eval_maxsim:

        def score_blend(
            qk: Tensor, qsl: Tensor, gk: Tensor, gsl: Tensor, q_lbl: np.ndarray, g_lbl: np.ndarray
        ) -> dict:
            ql = torch.as_tensor(q_lbl, device=device)
            gl = torch.as_tensor(g_lbl, device=device)
            chunks = []
            for i in range(0, len(qk), block):
                sc_cos = qk[i : i + block] @ gk.T
                # Compute MaxSim in memory-safe gallery blocks
                ms_parts = []
                qb = qsl[i : i + block]
                for j in range(0, len(gk), 1024):
                    ms_parts.append(omni_v4.OmniGrounding.maxsim_matrix(qb, gsl[j : j + 1024]))
                sc = 0.65 * sc_cos + 0.35 * torch.cat(ms_parts, dim=1)
                chunks.append(spoken_eval.rank(sc, ql[i : i + block, None] == gl[None]))
            order = torch.cat(chunks, 0).cpu().numpy()
            h = spoken_eval.hits(order).mean(0)
            return dict(
                r1=round(100.0 * float(h[0]), 2),
                r5=round(100.0 * float(h[1]), 2),
                r10=round(100.0 * float(h[2]), 2),
            )

        res["blend_maxsim"] = {
            "audio_to_rgb": score_blend(aud_k, aud_sl, img_k, img_sl, ds.owner, img_lbl),
            "rgb_to_audio": score_blend(img_k, img_sl, aud_k, aud_sl, img_lbl, ds.owner),
            "text_to_rgb": score_blend(txt_k, txt_sl, img_k, img_sl, ds.owner, img_lbl),
            "rgb_to_text": score_blend(img_k, img_sl, txt_k, txt_sl, img_lbl, ds.owner),
        }

    grounding.train()
    return res


@torch.inference_mode()
def evaluate_coco_probe(
    grounding: omni_v4.OmniGrounding,
    train_ds: OmniSpokenSplit,
    val_ds: OmniSpokenSplit,
    annotations_zip: Path,
    device: torch.device,
    batch: int = 512,
) -> dict:
    """Exact frozen ridge COCO 80-class multi-label probe matching experiments/multimodal/object_probe.py."""
    grounding.eval()
    # Reuse exact support rows & ground-truth 80-class matrix from object_probe.py!
    src_meta = spoken.load("train")
    val_meta = spoken.load("val")
    train_rows = object_probe.support(src_meta.owner)
    obj, _, _ = object_probe.targets(annotations_zip, [src_meta, val_meta])
    y_train = obj["train"][src_meta.owner[train_rows]]
    y_val_img = obj["val"]
    y_val_cap = obj["val"][val_ds.owner]

    def encode_split(ds: OmniSpokenSplit, rows: np.ndarray):
        # Vision (per-row via owner, deduplicated)
        img_ids = ds.owner[rows]
        u_img, inv_img = np.unique(img_ids, return_inverse=True)
        vk_list, vc_list = [], []
        for i in range(0, len(u_img), batch):
            idx = u_img[i : i + batch]
            cls = torch.from_numpy(np.array(ds.vis_cls[idx])).to(device, dtype=torch.float32)
            p8 = torch.from_numpy(np.array(ds.vis_p8[idx])).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                k, sl = grounding.encode_vision_feats(cls, p8)
            # Rich memory feature = concat(key, mean_slot, raw cls normalized)
            vk_list.append(k.float().cpu().numpy())
            vc_list.append(
                np.concatenate(
                    [
                        k.float().cpu().numpy(),
                        sl.float().mean(1).cpu().numpy(),
                        F.normalize(cls, dim=-1).cpu().numpy(),
                    ],
                    axis=1,
                )
            )
        rgb_key = np.concatenate(vk_list)[inv_img]
        rgb_mem = np.concatenate(vc_list)[inv_img]

        # Text
        tk_list, tm_list = [], []
        for i in range(0, len(rows), batch):
            idx = rows[i : i + batch]
            lm = torch.from_numpy(np.array(ds.txt_layers[idx])).to(device, dtype=torch.float32)
            sq = torch.from_numpy(np.array(ds.txt_seq[idx])).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                k, sl = grounding.encode_text_feats(lm, sq)
            tk_list.append(k.float().cpu().numpy())
            tm_list.append(
                np.concatenate([k.float().cpu().numpy(), sl.float().mean(1).cpu().numpy()], axis=1)
            )
        txt_key = np.concatenate(tk_list)
        txt_mem = np.concatenate(tm_list)

        # Audio
        ak_list, am_list = [], []
        for i in range(0, len(rows), batch):
            idx = rows[i : i + batch]
            lm = torch.from_numpy(np.array(ds.aud_layers[idx])).to(device, dtype=torch.float32)
            sm = torch.from_numpy(np.array(ds.aud_mid[idx])).to(device, dtype=torch.float32)
            st = torch.from_numpy(np.array(ds.aud_top[idx])).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                k, sl = grounding.encode_audio_feats(lm, sm, st)
            ak_list.append(k.float().cpu().numpy())
            am_list.append(
                np.concatenate([k.float().cpu().numpy(), sl.float().mean(1).cpu().numpy()], axis=1)
            )
        aud_key = np.concatenate(ak_list)
        aud_mem = np.concatenate(am_list)
        return dict(
            rgb_key=rgb_key,
            rgb_mem=rgb_mem,
            text_key=txt_key,
            text_mem=txt_mem,
            audio_key=aud_key,
            audio_mem=aud_mem,
        )

    tr = encode_split(train_ds, train_rows)
    # For val: evaluate rgb on 5,000 unique images; text & audio on all 25,035 captions (exact object_probe convention!)
    val_img_first = np.unique(val_ds.owner, return_index=True)[1]
    va_img = encode_split(val_ds, val_img_first)
    va_all = encode_split(val_ds, np.arange(val_ds.n_caps))

    out = {}
    for mod in ("rgb", "text", "audio"):
        for pt in ("key", "mem"):
            name = f"{mod}_{pt}"
            z_eval = va_img[name] if mod == "rgb" else va_all[name]
            y_eval = y_val_img if mod == "rgb" else y_val_cap
            sc = object_probe.fit(tr[name], y_train, z_eval)
            _, y_ord, end = object_probe.ranked(sc, y_eval)
            ap = object_probe.average_precision(y_ord, end)
            out[name] = round(100.0 * float(ap.mean()), 2)
    grounding.train()
    return out


def train_grounding(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_ds = OmniSpokenSplit(a.features, "train")
    dev_ds = OmniSpokenSplit(a.features, "dev")
    val_ds = OmniSpokenSplit(a.features, "val")
    flickr_ds = OmniSpokenSplit(a.features, "flickr", is_flickr=True)

    bundle = v3.load(a.base, device="cpu")
    omni_v4.attach_omni(bundle.model)
    grounding = bundle.model.omni.grounding.to(device).train()
    params = list(grounding.parameters())
    print(
        f"Training OmniGrounding STRICTLY on SpokenCOCO train ({train_ds.n_images} imgs, "
        f"{train_ds.n_caps} triplets): {sum(p.numel() for p in params):,} params, "
        f"epochs={a.epochs}, batch={a.batch}",
        flush=True,
    )

    steps_per_epoch = train_ds.n_images // a.batch
    total_steps = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05, betas=(0.9, 0.98))

    def lr_scale(step: int) -> float:
        warm = min(400, total_steps // 10)
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    rng = np.random.default_rng(a.seed)
    ema_state = {k: v.detach().clone() for k, v in grounding.state_dict().items()}
    ema_decay = 0.995
    best_dev = -1.0
    best_state = None
    step = 0
    t0 = time.perf_counter()

    for epoch in range(1, a.epochs + 1):
        # Permute all 117,263 unique training images -> EVERY batch has 100% distinct images!
        perm_imgs = rng.permutation(train_ds.n_images)
        ep_loss = 0.0
        for bi in range(steps_per_epoch):
            step += 1
            sc = lr_scale(step)
            for pg in opt.param_groups:
                pg["lr"] = a.lr * sc

            img_idx = perm_imgs[bi * a.batch : (bi + 1) * a.batch]
            b = len(img_idx)
            # Sample TWO DISTINCT spoken recordings per unique image (multi-positive + cross-speaker invariance!)
            cnts = train_ds.img_counts[img_idx]
            off1 = rng.integers(0, cnts)
            delta = np.where(cnts > 1, 1 + rng.integers(0, np.maximum(1, cnts - 1)), 0)
            off2 = (off1 + delta) % cnts
            cap1_idx = train_ds.img_first[img_idx] + off1
            cap2_idx = train_ds.img_first[img_idx] + off2
            cap_both = np.concatenate([cap1_idx, cap2_idx], axis=0)

            vis_cls = torch.from_numpy(np.array(train_ds.vis_cls[img_idx])).to(
                device, dtype=torch.float32
            )
            vis_p8 = torch.from_numpy(np.array(train_ds.vis_p8[img_idx])).to(
                device, dtype=torch.float32
            )
            txt_lm = torch.from_numpy(np.array(train_ds.txt_layers[cap_both])).to(
                device, dtype=torch.float32
            )
            txt_sq = torch.from_numpy(np.array(train_ds.txt_seq[cap_both])).to(
                device, dtype=torch.float32
            )
            aud_lm = torch.from_numpy(np.array(train_ds.aud_layers[cap_both])).to(
                device, dtype=torch.float32
            )
            aud_mid = torch.from_numpy(np.array(train_ds.aud_mid[cap_both])).to(
                device, dtype=torch.float32
            )
            aud_top = torch.from_numpy(np.array(train_ds.aud_top[cap_both])).to(
                device, dtype=torch.float32
            )
            mel_n = min(256, b)
            mel_u8 = torch.from_numpy(np.array(train_ds.mel[cap1_idx[:mel_n]])).to(device)

            if grounding.training:
                vis_p8 = F.dropout(vis_p8, p=0.12, training=True)
                aud_mid = F.dropout(aud_mid, p=0.12, training=True)
                aud_top = F.dropout(aud_top, p=0.12, training=True)
                txt_sq = F.dropout(txt_sq, p=0.06, training=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                kv, sv = grounding.encode_vision_feats(vis_cls, vis_p8)
                ka_all, sa_all = grounding.encode_audio_feats(aud_lm, aud_mid, aud_top)
                kt_all, st_all = grounding.encode_text_feats(txt_lm, txt_sq)
                ka1, ka2 = ka_all[:b], ka_all[b:]
                sa1 = sa_all[:b]
                kt1, kt2 = kt_all[:b], kt_all[b:]
                st1 = st_all[:b]
                km, sm = grounding.mel_enc(mel_u8)

                scale = grounding.logit_scale.exp().clamp(1.0, 65.0)
                mscale = grounding.maxsim_scale.exp().clamp(1.0, 50.0)
                s_scale = grounding.siglip_scale.exp().clamp(1.0, 65.0)
                s_bias = grounding.siglip_bias.clamp(-25.0, 0.0)

                # 1. Multi-Positive Image <-> 2x Spoken/Text InfoNCE + Full 2B Audio <-> Text InfoNCE
                l_nce = (
                    multipos_image_caption_infonce(kv, kt1, kt2, scale)
                    + multipos_image_caption_infonce(kv, ka1, ka2, scale)
                    + symmetric_infonce(ka_all, kt_all, scale)
                ) / 3.0

                # 2. Cross-Speaker & Visual-Paraphrase Invariance (two different speakers of SAME photo!)
                l_xspk = (
                    0.45 * symmetric_infonce(ka1, ka2, scale)
                    + 0.30 * symmetric_infonce(ka1, kt2, scale)
                    + 0.25 * symmetric_infonce(kt1, kt2, scale)
                )

                # 3. Multi-Positive SigLIP-2 sigmoid loss
                l_sig = (
                    multipos_siglip2(kv, kt1, kt2, s_scale, s_bias)
                    + multipos_siglip2(kv, ka1, ka2, s_scale, s_bias)
                    + siglip2_loss(ka1, kt1, s_scale, s_bias)
                ) / 3.0

                # 4. Symmetric M=8 slot MaxSim contrastive loss
                ms_n = min(256, b)
                l_ms = (
                    maxsim_infonce(sv[:ms_n], st1[:ms_n], mscale)
                    + maxsim_infonce(sv[:ms_n], sa1[:ms_n], mscale)
                    + maxsim_infonce(sa1[:ms_n], st1[:ms_n], mscale)
                ) / 3.0

                # 5. Online text->audio triplet self-distillation (transfers sharp lexical-visual geometry to speech!)
                with torch.no_grad():
                    t_logits_vr = (kt_all @ kv.T) * 18.0
                    p_t_vr = F.softmax(t_logits_vr, dim=-1)
                    p_t_rv = F.softmax(t_logits_vr.T, dim=-1)
                a_logits_vr = (ka_all @ kv.T) * 18.0
                l_distill = (
                    0.5
                    * (
                        F.kl_div(F.log_softmax(a_logits_vr, dim=-1), p_t_vr, reduction="batchmean")
                        + F.kl_div(
                            F.log_softmax(a_logits_vr.T, dim=-1), p_t_rv, reduction="batchmean"
                        )
                    )
                    + (1.0 - (ka_all * kt_all.detach()).sum(-1)).mean()
                )

                # 6. Universal 2-to-1 OmniFusion loss
                fn = min(512, b)
                f_rgb = grounding.fuse_modalities(
                    {"audio": (ka1[:fn], sa1[:fn]), "text": (kt1[:fn], st1[:fn])}, "rgb"
                )
                f_aud = grounding.fuse_modalities(
                    {"rgb": (kv[:fn], sv[:fn]), "text": (kt1[:fn], st1[:fn])}, "audio"
                )
                f_txt = grounding.fuse_modalities(
                    {"rgb": (kv[:fn], sv[:fn]), "audio": (ka1[:fn], sa1[:fn])}, "text"
                )
                l_fuse = (
                    symmetric_infonce(f_rgb, kv[:fn], scale)
                    + symmetric_infonce(f_aud, ka1[:fn], scale)
                    + symmetric_infonce(f_txt, kt1[:fn], scale)
                ) / 3.0

                # 7. MelToOmniAudio distillation (legacy 64x64 spectrogram -> WavLM space)
                l_mel = (
                    (1.0 - (km * ka1[:mel_n].detach()).sum(-1)).mean()
                    + 0.5 * (1.0 - (sm * sa1[:mel_n].detach()).sum(-1)).mean()
                    + 0.35 * symmetric_infonce(km, kv[:mel_n].detach(), scale)
                    + 0.35 * symmetric_infonce(km, kt1[:mel_n].detach(), scale)
                )

                # 8. LeJEPA SIGReg isotropic regularizer
                l_reg = (sigreg_loss(kv) + sigreg_loss(ka1) + sigreg_loss(kt1)) / 3.0

                loss = (
                    1.15 * l_nce
                    + 0.45 * l_xspk
                    + 0.35 * l_sig
                    + 0.35 * l_ms
                    + 0.55 * l_distill
                    + 0.35 * l_fuse
                    + 0.40 * l_mel
                    + 0.03 * l_reg
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            with torch.no_grad():
                d_cur = min(ema_decay, 1.0 - 1.0 / (step + 10.0))
                for k_name, v_ten in grounding.state_dict().items():
                    if v_ten.is_floating_point():
                        ema_state[k_name].mul_(d_cur).add_(v_ten.detach(), alpha=1.0 - d_cur)
                    else:
                        ema_state[k_name].copy_(v_ten)
            ep_loss += float(loss.item())

        dt = time.perf_counter() - t0
        msg = f"epoch {epoch:2d}/{a.epochs} ({dt / 60:.1f}m) loss={ep_loss / steps_per_epoch:.4f} scale={grounding.logit_scale.exp().item():.1f}"
        if epoch % 2 == 0 or epoch == a.epochs or epoch == 1:
            # Evaluate EMA weights strictly on dev!
            live_backup = {k: v.detach().clone() for k, v in grounding.state_dict().items()}
            grounding.load_state_dict(ema_state, strict=True)
            dev_res = evaluate_retrieval(grounding, dev_ds, device, eval_maxsim=False)
            grounding.load_state_dict(live_backup, strict=True)
            sv_r = dev_res["single_vec"]
            score = (
                sv_r["audio_to_rgb"]["r1"]
                + sv_r["rgb_to_audio"]["r1"]
                + sv_r["text_to_rgb"]["r1"]
                + sv_r["rgb_to_text"]["r1"]
                + sv_r["audio_to_text"]["r1"]
            ) / 5.0
            print(
                f"{msg} | DEV(EMA) a2r={sv_r['audio_to_rgb']['r1']} r2a={sv_r['rgb_to_audio']['r1']} "
                f"t2r={sv_r['text_to_rgb']['r1']} r2t={sv_r['rgb_to_text']['r1']} "
                f"a2t={sv_r['audio_to_text']['r1']} both2r={sv_r['both_to_rgb']['r1']} mean={score:.2f}",
                flush=True,
            )
            if score > best_dev:
                best_dev = score
                best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
        else:
            print(msg, flush=True)

    # Restore best dev checkpoint and run full held-out SpokenCOCO val + Zero-Shot Flickr8k + COCO Probe!
    if best_state is not None:
        grounding.load_state_dict(best_state, strict=True)
    sha = omni_v4.save(
        a.out,
        bundle.model,
        a.base,
        meta={"grounding_epochs": a.epochs, "best_dev_mean_r1": round(best_dev, 3)},
    )
    print(f"Saved best grounding checkpoint: {a.out} sha={sha[:16]}", flush=True)

    val_res = evaluate_retrieval(grounding, val_ds, device, eval_maxsim=True, eval_mel=True)
    flk_res = evaluate_retrieval(grounding, flickr_ds, device, eval_maxsim=True, eval_mel=True)
    probe_res = evaluate_coco_probe(
        grounding, train_ds, val_ds, spoken_data.SOURCE / spoken_data.ANNOTATIONS, device
    )
    summary = {
        "model": a.out.stem,
        "sha256": sha,
        "best_dev_mean_r1": round(best_dev, 2),
        "spokencoco_val": val_res,
        "flickr8k_zero_shot": flk_res,
        "coco_80class_probe_val": probe_res,
    }
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(summary, indent=2) + "\n")
    print("=== HELD-OUT SPOKENCOCO VAL (5,000 photos, 25,035 captions) ===", flush=True)
    print(json.dumps(val_res, indent=2), flush=True)
    print("=== ZERO-SHOT FLICKR8K (1,000 photos, 5,000 captions) ===", flush=True)
    print(json.dumps(flk_res, indent=2), flush=True)
    print("=== COCO 80-CLASS OBJECT PROBE (VAL) ===", flush=True)
    print(json.dumps(probe_res, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("models/multimodal/fiber_v3_s0.pt"))
    p.add_argument("--features", type=Path, default=Path("scratch/omni_spoken"))
    p.add_argument("--out", type=Path, default=Path("models/multimodal/fiber_v4_grounding.pt"))
    p.add_argument(
        "--report", type=Path, default=Path("results/multimodal/omni_v4/grounding_report.json")
    )
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_grounding(p.parse_args())


if __name__ == "__main__":
    main()
