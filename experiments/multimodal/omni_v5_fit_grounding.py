"""Train Universal Fiber-JEPA v5 OmniGrounding + OmniCTF Reranker STRICTLY on SpokenCOCO `train`.

Plays 100% strictly by the rules:
  - Trains ONLY on SpokenCOCO `train` (117,263 images, 587,064 spoken triplets).
  - ZERO access to `dev`, `val`, or `flickr` during gradient updates (`dev` is used strictly for
    checkpoint & blend selection; `val` and zero-shot `flickr` are evaluated strictly after training).
  - Pure self-supervised Large front-ends (`DINOv2-Reg-Large`, `WavLM-Large`, `RoBERTa-Large`) —
    ZERO CLIP, ZERO vision-text, ZERO caption/COCO/ASR pretraining.

Two-Stage Frontier Training Recipe:
  - Stage 1 (Dual-Encoder + M=12 Slots + Momentum Queue Q=16,384 Hard Negatives):
      1. Multi-positive 2x-caption Image <-> Speech/Text InfoNCE with false-negative-masked
         EMA Momentum Queue (Q=16,384 -> 17,408 distractors/step!).
      2. Cross-speaker & paraphrase invariance (`a1<->a2`, `a1<->t2`, `t1<->t2`).
      3. Multi-positive SigLIP-2 sigmoid contrastive loss.
      4. Symmetric M=12 Slot MaxSim late-interaction InfoNCE across all 3 pairs.
      5. Online `text -> audio` relational KL + cosine distillation (batch + queue).
      6. Universal 2-to-1 OmniFusion loss + MelToOmniAudioV5 distillation + SIGReg + EMA.
  - Stage 2 (Universal Coarse-to-Fine Cross-Attention Reranker `OmniCTFReranker`):
      Mines top-15 hardest in-batch distractors per query on SpokenCOCO `train` and trains
      fine-grained 64-patch <-> 48-audio-seg / 32-text-seg bidirectional cross-attention
      (always `seq_a = vision`, `seq_b = speech or text`) with ListNet + binary hard-negative BCE.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from fiberjepa import omni_v5, v3

from . import flickr_data, object_probe, spoken, spoken_data, spoken_eval
from .robot_data import ensure


def sigreg_loss(z: Tensor, num_proj: int = 32) -> Tensor:
    x = z.float()
    x = (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp_min(1e-4)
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


def queued_multipos_image_caption_infonce(
    kv: Tensor,
    kc1: Tensor,
    kc2: Tensor,
    img_ids: Tensor,
    q_v: Tensor,
    q_c: Tensor,
    q_ids: Tensor,
    q_filled: int,
    scale: Tensor,
) -> Tensor:
    """Multi-positive symmetric InfoNCE with false-negative-masked EMA Momentum Queue."""
    b = len(kv)
    dev = kv.device
    kc = torch.cat((kc1, kc2), dim=0)  # [2B, D]
    logits_b = (kv @ kc.T) * scale  # [B, 2B]
    idx = torch.arange(b, device=dev)

    if q_filled > 0:
        qv = q_v[:q_filled]
        qc = q_c[:q_filled]
        qid = q_ids[:q_filled]
        # Mask any queue item sharing the same COCO image_id as a query (zero false negatives!)
        same_img = img_ids[:, None] == qid[None, :]  # [B, Q]

        # Image -> (2B batch captions + Q queued captions)
        logits_v2q = (kv @ qc.T) * scale  # [B, Q]
        logits_v2q = logits_v2q.masked_fill(same_img, -1e4)
        logits_v2all = torch.cat((logits_b, logits_v2q), dim=1)  # [B, 2B + Q]
        log_p_v2c = F.log_softmax(logits_v2all, dim=-1)
        l_v2c = -0.5 * (log_p_v2c[idx, idx] + log_p_v2c[idx, idx + b]).mean()

        # 2B Captions -> (B batch images + Q queued images)
        logits_c2q = (kc @ qv.T) * scale  # [2B, Q]
        same_img2 = same_img.repeat(2, 1)  # [2B, Q]
        logits_c2q = logits_c2q.masked_fill(same_img2, -1e4)
        logits_c2all = torch.cat((logits_b.T, logits_c2q), dim=1)  # [2B, B + Q]
        lbl_c2v = idx.repeat(2)
        l_c2v = F.cross_entropy(logits_c2all, lbl_c2v)
    else:
        log_p_v2c = F.log_softmax(logits_b, dim=-1)
        l_v2c = -0.5 * (log_p_v2c[idx, idx] + log_p_v2c[idx, idx + b]).mean()
        l_c2v = F.cross_entropy(logits_b.T, idx.repeat(2))

    return 0.5 * (l_c2v + l_v2c)


def multipos_siglip2(kv: Tensor, kc1: Tensor, kc2: Tensor, scale: Tensor, bias: Tensor) -> Tensor:
    b = len(kv)
    kc = torch.cat((kc1, kc2), dim=0)
    logits = (kv @ kc.T) * scale + bias
    eye = torch.eye(b, device=kv.device, dtype=logits.dtype)
    pos = torch.cat((eye, eye), dim=1)
    targets = 2.0 * pos - 1.0
    return -F.logsigmoid(targets * logits).sum() / (2.0 * b)


def siglip2_loss(q: Tensor, k: Tensor, scale: Tensor, bias: Tensor) -> Tensor:
    logits = (q @ k.T) * scale + bias
    n = len(q)
    targets = 2.0 * torch.eye(n, device=q.device, dtype=logits.dtype) - 1.0
    return -F.logsigmoid(targets * logits).sum() / n


def maxsim_infonce(q_slots: Tensor, k_slots: Tensor, scale: Tensor) -> Tensor:
    sim = omni_v5.OmniGroundingV5.maxsim_matrix(q_slots, k_slots) * scale
    labels = torch.arange(len(q_slots), device=q_slots.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))


class MomentumQueue:
    """FIFO ring buffer of unit-normalized EMA keys + image IDs for 16K+ hard-negative InfoNCE."""

    def __init__(self, size: int, dim: int, device: torch.device):
        self.size = size
        self.vis = torch.zeros((size, dim), device=device, dtype=torch.float32)
        self.aud = torch.zeros((size, dim), device=device, dtype=torch.float32)
        self.txt = torch.zeros((size, dim), device=device, dtype=torch.float32)
        self.ids = torch.full((size,), -1, device=device, dtype=torch.long)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, kv: Tensor, ka: Tensor, kt: Tensor, img_ids: Tensor):
        n = len(kv)
        if n >= self.size:
            self.vis.copy_(kv[-self.size :].float())
            self.aud.copy_(ka[-self.size :].float())
            self.txt.copy_(kt[-self.size :].float())
            self.ids.copy_(img_ids[-self.size :])
            self.ptr = 0
            self.filled = self.size
            return
        end = self.ptr + n
        if end <= self.size:
            self.vis[self.ptr : end].copy_(kv.float())
            self.aud[self.ptr : end].copy_(ka.float())
            self.txt[self.ptr : end].copy_(kt.float())
            self.ids[self.ptr : end].copy_(img_ids)
        else:
            first = self.size - self.ptr
            rem = n - first
            self.vis[self.ptr :].copy_(kv[:first].float())
            self.aud[self.ptr :].copy_(ka[:first].float())
            self.txt[self.ptr :].copy_(kt[:first].float())
            self.ids[self.ptr :].copy_(img_ids[:first])
            self.vis[:rem].copy_(kv[first:].float())
            self.aud[:rem].copy_(ka[first:].float())
            self.txt[:rem].copy_(kt[first:].float())
            self.ids[:rem].copy_(img_ids[first:])
        self.ptr = end % self.size
        self.filled = min(self.size, self.filled + n)


class OmniV5SpokenSplit:
    """Memory-mapped access to pre-extracted pure-SSL Large SpokenCOCO or Flickr8k features."""

    def __init__(self, root: Path, split: str, *, is_flickr: bool = False):
        self.split = split
        self.is_flickr = is_flickr
        d = root / ("flickr" if is_flickr else split)
        self.vis_cls4 = np.load(d / "vis_cls4.npy", mmap_mode="r")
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
        ensure(len(self.vis_cls4) == int(self.owner.max()) + 1, f"{split} image count mismatch")
        ensure(
            len(self.aud_layers) == len(self.owner) == len(self.txt_layers), f"{split} row mismatch"
        )
        order = np.argsort(self.owner, kind="stable")
        _, first, counts = np.unique(self.owner[order], return_index=True, return_counts=True)
        self.img_first = first
        self.img_counts = counts
        self.n_images = len(self.vis_cls4)
        self.n_caps = len(self.owner)


@torch.inference_mode()
def evaluate_retrieval_v5(
    grounding: omni_v5.OmniGroundingV5,
    ds: OmniV5SpokenSplit,
    device: torch.device,
    *,
    batch: int = 512,
    block: int = 512,
    eval_maxsim: bool = True,
    eval_ctf: bool = False,
    ctf_top_k: int = 64,
    ctf_weight: float = 0.25,
    eval_mel: bool = False,
) -> dict:
    """Exact full-gallery retrieval matching spoken_eval.py (exact tie credit + swap controls + OmniCTF)."""
    grounding.eval()
    n_img = ds.n_images
    n_cap = ds.n_caps
    alt = spoken_eval.replacement(ds.owner, ds.phrase)

    # 1. Encode all unique images
    v_keys, v_slots, v_toks = [], [], []
    for i in range(0, n_img, batch):
        cls4 = torch.from_numpy(np.array(ds.vis_cls4[i : i + batch])).to(
            device, dtype=torch.float32
        )
        p8 = torch.from_numpy(np.array(ds.vis_p8[i : i + batch])).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            k, sl, tok = grounding.encode_vision_feats(cls4, p8)
        v_keys.append(k.float())
        v_slots.append(sl.float())
        if eval_ctf:
            v_toks.append(tok.to(torch.bfloat16))
    img_k = torch.cat(v_keys, 0)
    img_sl = torch.cat(v_slots, 0)
    img_tok = torch.cat(v_toks, 0) if eval_ctf else None

    # 2. Encode unique text phrases (exact bitwise ties)
    first_t, inv_t = spoken_eval.first_index(ds.phrase)
    t_keys, t_slots, t_toks = [], [], []
    for i in range(0, len(first_t), batch):
        idx = first_t[i : i + batch]
        lm = torch.from_numpy(np.array(ds.txt_layers[idx])).to(device, dtype=torch.float32)
        sq = torch.from_numpy(np.array(ds.txt_seq[idx])).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            k, sl, tok = grounding.encode_text_feats(lm, sq)
        t_keys.append(k.float())
        t_slots.append(sl.float())
        if eval_ctf:
            t_toks.append(tok.to(torch.bfloat16).cpu())
    inv_t_t = torch.as_tensor(inv_t, dtype=torch.long, device=device)
    txt_k = torch.cat(t_keys, 0).index_select(0, inv_t_t)
    txt_sl = torch.cat(t_slots, 0).index_select(0, inv_t_t)
    txt_tok_u = torch.cat(t_toks, 0) if eval_ctf else None

    # 3. Encode all spoken recordings (WavLM-Large)
    a_keys, a_slots, a_toks, m_keys = [], [], [], []
    for i in range(0, n_cap, batch):
        lm = torch.from_numpy(np.array(ds.aud_layers[i : i + batch])).to(
            device, dtype=torch.float32
        )
        sm = torch.from_numpy(np.array(ds.aud_mid[i : i + batch])).to(device, dtype=torch.float32)
        st = torch.from_numpy(np.array(ds.aud_top[i : i + batch])).to(device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            k, sl, tok = grounding.encode_audio_feats(lm, sm, st)
            if eval_mel:
                mel = torch.from_numpy(np.array(ds.mel[i : i + batch])).to(device)
                km, _ = grounding.mel_enc(mel)
                m_keys.append(km.float())
        a_keys.append(k.float())
        a_slots.append(sl.float())
        if eval_ctf:
            a_toks.append(tok.to(torch.bfloat16).cpu())
    aud_k = torch.cat(a_keys, 0)
    aud_sl = torch.cat(a_slots, 0)
    aud_tok_cpu = torch.cat(a_toks, 0) if eval_ctf else None
    mel_k = torch.cat(m_keys, 0) if eval_mel else None

    # 4. Joint 2-to-1 fusion queries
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

    def compute_coarse_scores(qk: Tensor, qsl: Tensor, gk: Tensor, gsl: Tensor) -> Tensor:
        """Compute full [Nq, Ng] coarse matrix (0.65 * cosine + 0.35 * MaxSim12) in memory-safe blocks."""
        nq, ng = len(qk), len(gk)
        out_m = torch.empty((nq, ng), dtype=torch.float32, device="cpu")
        for i in range(0, nq, block):
            sc_cos = qk[i : i + block] @ gk.T
            ms_parts = []
            qb = qsl[i : i + block]
            for j in range(0, ng, 1024):
                ms_parts.append(omni_v5.OmniGroundingV5.maxsim_matrix(qb, gsl[j : j + 1024]))
            out_m[i : i + block] = (0.65 * sc_cos + 0.35 * torch.cat(ms_parts, dim=1)).cpu()
        return out_m

    def score_from_matrix(sc_cpu: Tensor, q_lbl: np.ndarray, g_lbl: np.ndarray) -> dict:
        ql = torch.as_tensor(q_lbl, device=device)
        gl = torch.as_tensor(g_lbl, device=device)
        chunks = []
        for i in range(0, len(sc_cpu), block):
            sc = sc_cpu[i : i + block].to(device)
            chunks.append(spoken_eval.rank(sc, ql[i : i + block, None] == gl[None]))
        order = torch.cat(chunks, 0).cpu().numpy()
        h = spoken_eval.hits(order).mean(0)
        return dict(
            r1=round(100.0 * float(h[0]), 2),
            r5=round(100.0 * float(h[1]), 2),
            r10=round(100.0 * float(h[2]), 2),
        )

    def score_ctf_rerank(
        sc_cpu: Tensor,
        q_lbl: np.ndarray,
        g_lbl: np.ndarray,
        *,
        q_is_vis: bool,
        lang_tok_cpu: Tensor,
        lang_inv: np.ndarray | None = None,
        top_k: int = 64,
        alpha: float = 0.25,
        pair_batch: int = 1024,
    ) -> dict:
        """Universal Coarse-to-Fine reranking of top-K candidates via OmniCTFReranker."""
        nq, ng = sc_cpu.shape
        k_eff = min(top_k, ng)
        top_vals, top_idx = torch.topk(sc_cpu, k=k_eff, dim=1)  # [Nq, K] on CPU
        ctf_scores = torch.empty((nq, k_eff), dtype=torch.float32, device="cpu")
        q_chunk = max(1, pair_batch // k_eff)
        for i in range(0, nq, q_chunk):
            i2 = min(i + q_chunk, nq)
            m = i2 - i
            cand = top_idx[i:i2]  # [m, K]
            if q_is_vis:
                # Query = vision [i..i2], Gallery = language (audio or text)
                v_t = img_tok[i:i2, None].expand(m, k_eff, -1, -1).reshape(m * k_eff, 64, -1)
                c_flat = cand.reshape(-1)
                if lang_inv is not None:
                    c_flat = torch.as_tensor(lang_inv[c_flat.numpy()], dtype=torch.long)
                l_t = lang_tok_cpu[c_flat].to(device, non_blocking=True)
            else:
                # Query = language [i..i2], Gallery = vision
                q_ids = torch.arange(i, i2, dtype=torch.long)
                if lang_inv is not None:
                    q_ids = torch.as_tensor(lang_inv[q_ids.numpy()], dtype=torch.long)
                l_q = lang_tok_cpu[q_ids].to(device, non_blocking=True)
                l_t = l_q[:, None].expand(m, k_eff, -1, -1).reshape(m * k_eff, l_q.shape[1], -1)
                v_t = img_tok[cand.reshape(-1).to(device)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = grounding.ctf.score_pairs(v_t.float(), l_t.float()).float()
            ctf_scores[i:i2] = lg.reshape(m, k_eff).cpu()

        # Blend coarse score + scaled CTF reranker strictly inside top-K!
        rerank_val = top_vals + alpha * (ctf_scores * 0.08)
        # Exact 3-column [above, ties, good] matching spoken_eval.rank() bit-for-bit!
        ql = torch.as_tensor(q_lbl, dtype=torch.long)
        gl = torch.as_tensor(g_lbl, dtype=torch.long)
        ans_top = gl[top_idx] == ql[:, None]  # [Nq, K]
        has_pos = ans_top.any(dim=1)  # [Nq]
        order_out = spoken_eval.rank(rerank_val, ans_top)  # [Nq, 3]
        if not bool(has_pos.all()):
            miss_idx = torch.nonzero(~has_pos, as_tuple=False).squeeze(1)
            for j0 in range(0, len(miss_idx), block):
                sub = miss_idx[j0 : j0 + block]
                ord_c = spoken_eval.rank(
                    sc_cpu[sub].to(device), ql[sub, None].to(device) == gl[None].to(device)
                ).cpu()
                ord_c[:, 0] = ord_c[:, 0].clamp_min(k_eff)
                order_out[sub] = ord_c
        h = spoken_eval.hits(order_out.numpy()).mean(0)
        return dict(
            r1=round(100.0 * float(h[0]), 2),
            r5=round(100.0 * float(h[1]), 2),
            r10=round(100.0 * float(h[2]), 2),
        )

    def compute_cosine_scores(qk: Tensor, gk: Tensor) -> Tensor:
        """Exact single-vector cosine score matrix [Nq, Ng] on CPU for clean Residual OmniCTF reranking."""
        nq, ng = len(qk), len(gk)
        out_m = torch.empty((nq, ng), dtype=torch.float32, device="cpu")
        for i in range(0, nq, block):
            out_m[i : i + block] = (qk[i : i + block] @ gk.T).cpu()
        return out_m

    if eval_maxsim or eval_ctf:
        if eval_maxsim:
            sc_a2r_ms = compute_coarse_scores(aud_k, aud_sl, img_k, img_sl)
            sc_r2a_ms = sc_a2r_ms.T.contiguous()
            sc_t2r_ms = compute_coarse_scores(txt_k, txt_sl, img_k, img_sl)
            sc_r2t_ms = sc_t2r_ms.T.contiguous()
            res["blend_maxsim"] = {
                "audio_to_rgb": score_from_matrix(sc_a2r_ms, ds.owner, img_lbl),
                "rgb_to_audio": score_from_matrix(sc_r2a_ms, img_lbl, ds.owner),
                "text_to_rgb": score_from_matrix(sc_t2r_ms, ds.owner, img_lbl),
                "rgb_to_text": score_from_matrix(sc_r2t_ms, img_lbl, ds.owner),
            }
        if eval_ctf and aud_tok_cpu is not None and txt_tok_u is not None:
            sc_a2r_cos = compute_cosine_scores(aud_k, img_k)
            sc_r2a_cos = sc_a2r_cos.T.contiguous()
            sc_t2r_cos = compute_cosine_scores(txt_k, img_k)
            sc_r2t_cos = sc_t2r_cos.T.contiguous()
            res["omni_ctf"] = {
                "audio_to_rgb": score_ctf_rerank(
                    sc_a2r_cos,
                    ds.owner,
                    img_lbl,
                    q_is_vis=False,
                    lang_tok_cpu=aud_tok_cpu,
                    top_k=ctf_top_k,
                    alpha=ctf_weight,
                ),
                "rgb_to_audio": score_ctf_rerank(
                    sc_r2a_cos,
                    img_lbl,
                    ds.owner,
                    q_is_vis=True,
                    lang_tok_cpu=aud_tok_cpu,
                    top_k=ctf_top_k,
                    alpha=ctf_weight,
                ),
                "text_to_rgb": score_ctf_rerank(
                    sc_t2r_cos,
                    ds.owner,
                    img_lbl,
                    q_is_vis=False,
                    lang_tok_cpu=txt_tok_u,
                    lang_inv=inv_t,
                    top_k=ctf_top_k,
                    alpha=ctf_weight,
                ),
                "rgb_to_text": score_ctf_rerank(
                    sc_r2t_cos,
                    img_lbl,
                    ds.owner,
                    q_is_vis=True,
                    lang_tok_cpu=txt_tok_u,
                    lang_inv=inv_t,
                    top_k=ctf_top_k,
                    alpha=ctf_weight,
                ),
            }

    grounding.train()
    return res


@torch.inference_mode()
def evaluate_coco_probe_v5(
    grounding: omni_v5.OmniGroundingV5,
    train_ds: OmniV5SpokenSplit,
    val_ds: OmniV5SpokenSplit,
    annotations_zip: Path,
    device: torch.device,
    batch: int = 512,
) -> dict:
    """Exact frozen ridge COCO 80-class multi-label probe matching experiments/multimodal/object_probe.py."""
    grounding.eval()
    src_meta = spoken.load("train")
    val_meta = spoken.load("val")
    train_rows = object_probe.support(src_meta.owner)
    obj, _, _ = object_probe.targets(annotations_zip, [src_meta, val_meta])
    y_train = obj["train"][src_meta.owner[train_rows]]
    y_val_img = obj["val"]
    y_val_cap = obj["val"][val_ds.owner]

    def encode_split(ds: OmniV5SpokenSplit, rows: np.ndarray):
        img_ids = ds.owner[rows]
        u_img, inv_img = np.unique(img_ids, return_inverse=True)
        vk_list, vc_list = [], []
        w_v = F.softmax(grounding.vis_cls_logits.float(), dim=0)
        for i in range(0, len(u_img), batch):
            idx = u_img[i : i + batch]
            cls4 = torch.from_numpy(np.array(ds.vis_cls4[idx])).to(device, dtype=torch.float32)
            p8 = torch.from_numpy(np.array(ds.vis_p8[idx])).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                k, sl, _ = grounding.encode_vision_feats(cls4, p8)
            g_raw = F.normalize(
                torch.einsum("l,bld->bd", w_v, F.layer_norm(cls4, (cls4.shape[-1],))), dim=-1
            )
            vk_list.append(k.float().cpu().numpy())
            vc_list.append(
                np.concatenate(
                    [
                        k.float().cpu().numpy(),
                        sl.float().mean(1).cpu().numpy(),
                        g_raw.cpu().numpy(),
                    ],
                    axis=1,
                )
            )
        rgb_key = np.concatenate(vk_list)[inv_img]
        rgb_mem = np.concatenate(vc_list)[inv_img]

        tk_list, tm_list = [], []
        w_t = F.softmax(grounding.txt_layer_logits.float(), dim=0)
        for i in range(0, len(rows), batch):
            idx = rows[i : i + batch]
            lm = torch.from_numpy(np.array(ds.txt_layers[idx])).to(device, dtype=torch.float32)
            sq = torch.from_numpy(np.array(ds.txt_seq[idx])).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                k, sl, _ = grounding.encode_text_feats(lm, sq)
            g_raw = F.normalize(
                torch.einsum("l,bld->bd", w_t, F.layer_norm(lm, (lm.shape[-1],))), dim=-1
            )
            tk_list.append(k.float().cpu().numpy())
            tm_list.append(
                np.concatenate(
                    [
                        k.float().cpu().numpy(),
                        sl.float().mean(1).cpu().numpy(),
                        g_raw.cpu().numpy(),
                    ],
                    axis=1,
                )
            )
        txt_key = np.concatenate(tk_list)
        txt_mem = np.concatenate(tm_list)

        ak_list, am_list = [], []
        w_a = F.softmax(grounding.aud_layer_logits.float(), dim=0)
        for i in range(0, len(rows), batch):
            idx = rows[i : i + batch]
            lm = torch.from_numpy(np.array(ds.aud_layers[idx])).to(device, dtype=torch.float32)
            sm = torch.from_numpy(np.array(ds.aud_mid[idx])).to(device, dtype=torch.float32)
            st = torch.from_numpy(np.array(ds.aud_top[idx])).to(device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                k, sl, _ = grounding.encode_audio_feats(lm, sm, st)
            g_raw = F.normalize(
                torch.einsum("l,bld->bd", w_a, F.layer_norm(lm, (lm.shape[-1],))), dim=-1
            )
            ak_list.append(k.float().cpu().numpy())
            am_list.append(
                np.concatenate(
                    [
                        k.float().cpu().numpy(),
                        sl.float().mean(1).cpu().numpy(),
                        g_raw.cpu().numpy(),
                    ],
                    axis=1,
                )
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


class _FastBatchPrefetcher:
    """Multi-threaded fp16 batch prefetcher overlapping RAM gather 100% with BF16 GPU compute."""

    def __init__(
        self,
        ds: OmniV5SpokenSplit,
        batch: int,
        seed: int,
        *,
        two_caps: bool = True,
        workers: int = 6,
    ):
        self.ds = ds
        self.batch = batch
        self.two_caps = two_caps
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(maxsize=workers + 2)
        self._idx_q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._worker, daemon=True) for _ in range(workers)]
        for t in self._threads:
            t.start()

    def start_epoch(self) -> int:
        perm = self.rng.permutation(self.ds.n_images)
        n_steps = self.ds.n_images // self.batch
        for bi in range(n_steps):
            img_idx = perm[bi * self.batch : (bi + 1) * self.batch]
            cnts = self.ds.img_counts[img_idx]
            off1 = self.rng.integers(0, cnts)
            cap1 = self.ds.img_first[img_idx] + off1
            if self.two_caps:
                delta = np.where(cnts > 1, 1 + self.rng.integers(0, np.maximum(1, cnts - 1)), 0)
                cap2 = self.ds.img_first[img_idx] + ((off1 + delta) % cnts)
                caps = np.concatenate([cap1, cap2], axis=0)
            else:
                caps = cap1
            self._idx_q.put((img_idx, cap1, caps))
        return n_steps

    def _worker(self):
        ds = self.ds
        while not self._stop.is_set():
            try:
                img_idx, cap1, caps = self._idx_q.get(timeout=0.2)
            except queue.Empty:
                continue
            mel_n = min(256, len(img_idx))
            item = (
                torch.from_numpy(img_idx.astype(np.int64)),
                torch.from_numpy(np.ascontiguousarray(ds.vis_cls4[img_idx])),
                torch.from_numpy(np.ascontiguousarray(ds.vis_p8[img_idx])),
                torch.from_numpy(np.ascontiguousarray(ds.txt_layers[caps])),
                torch.from_numpy(np.ascontiguousarray(ds.txt_seq[caps])),
                torch.from_numpy(np.ascontiguousarray(ds.aud_layers[caps])),
                torch.from_numpy(np.ascontiguousarray(ds.aud_mid[caps])),
                torch.from_numpy(np.ascontiguousarray(ds.aud_top[caps])),
                torch.from_numpy(np.ascontiguousarray(ds.mel[cap1[:mel_n]]))
                if self.two_caps
                else None,
            )
            while not self._stop.is_set():
                try:
                    self.q.put(item, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next_batch(self):
        return self.q.get()

    def close(self):
        self._stop.set()


def train_ctf_stage2(
    grounding: omni_v5.OmniGroundingV5,
    train_ds: OmniV5SpokenSplit,
    dev_ds: OmniV5SpokenSplit,
    device: torch.device,
    *,
    epochs: int = 8,
    batch: int = 1024,
    n_hard: int = 23,
    lr: float = 3e-4,
    seed: int = 0,
    save_fn=None,
) -> float:
    """Stage 2: Train OmniCTFReranker on top-15 mined hard negatives strictly on SpokenCOCO train."""
    for p in grounding.parameters():
        p.requires_grad_(False)
    for p in grounding.ctf.parameters():
        p.requires_grad_(True)
    grounding.eval()
    grounding.ctf.train()

    ctf_params = list(grounding.ctf.parameters())
    print(
        f"[Stage-2 OmniCTF] Training {sum(p.numel() for p in ctf_params):,} params, "
        f"epochs={epochs}, B={batch}, hard_negs={n_hard}",
        flush=True,
    )
    steps_per_epoch = train_ds.n_images // batch
    total_steps = steps_per_epoch * epochs
    opt = torch.optim.AdamW(ctf_params, lr=lr, weight_decay=0.04, betas=(0.9, 0.98))
    prefetch = _FastBatchPrefetcher(train_ds, batch, seed + 4242, two_caps=False, workers=6)
    t0 = time.perf_counter()
    step = 0

    try:
        for ep in range(1, epochs + 1):
            n_st = prefetch.start_epoch()
            ep_loss = 0.0
            for _ in range(n_st):
                step += 1
                warm = min(200, total_steps // 10)
                sc = (
                    (step / max(1, warm))
                    if step < warm
                    else (
                        0.04
                        + 0.96
                        * 0.5
                        * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
                    )
                )
                for pg in opt.param_groups:
                    pg["lr"] = lr * sc

                _, vc, vp, tl, ts, al, am, at, _ = prefetch.next_batch()
                b = len(vc)
                vis_cls4 = vc.to(device, non_blocking=True).float()
                vis_p8 = vp.to(device, non_blocking=True).float()
                txt_lm = tl.to(device, non_blocking=True).float()
                txt_sq = ts.to(device, non_blocking=True).float()
                aud_lm = al.to(device, non_blocking=True).float()
                aud_mid = am.to(device, non_blocking=True).float()
                aud_top = at.to(device, non_blocking=True).float()

                with (
                    torch.no_grad(),
                    torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
                ):
                    kv, _, tv = grounding.encode_vision_feats(vis_cls4, vis_p8)
                    ka, _, ta = grounding.encode_audio_feats(aud_lm, aud_mid, aud_top)
                    kt, _, tt = grounding.encode_text_feats(txt_lm, txt_sq)
                    eye_mask = torch.eye(b, device=device, dtype=torch.bool)
                    sim_va = (kv @ ka.T).masked_fill(eye_mask, -1e4)
                    sim_vt = (kv @ kt.T).masked_fill(eye_mask, -1e4)
                    hard_a_for_v = sim_va.topk(n_hard, dim=1).indices
                    hard_v_for_a = sim_va.T.topk(n_hard, dim=1).indices
                    hard_t_for_v = sim_vt.topk(n_hard, dim=1).indices
                    hard_v_for_t = sim_vt.T.topk(n_hard, dim=1).indices

                m_anc = min(96, b)
                anc = torch.randperm(b, device=device)[:m_anc]
                opt.zero_grad(set_to_none=True)

                def ctf_listnet_loss(
                    v_tok: Tensor,
                    l_tok: Tensor,
                    kv_u: Tensor,
                    kl_u: Tensor,
                    hard_l: Tensor,
                    hard_v: Tensor,
                ) -> Tensor:
                    # Residual reranking over exact Stage-1 cosine similarity -> focuses 100% on hard distractors!
                    l_idx = torch.cat((anc[:, None], hard_l[anc]), dim=1)
                    v_rep = (
                        v_tok[anc, None]
                        .expand(m_anc, 1 + n_hard, -1, -1)
                        .reshape(-1, v_tok.shape[1], v_tok.shape[2])
                    )
                    l_sel = l_tok[l_idx.reshape(-1)]
                    cos_v2l = (kv_u[anc, None] * kl_u[l_idx]).sum(-1) * 14.0
                    lg_v2l = cos_v2l + grounding.ctf.score_pairs(v_rep, l_sel).reshape(
                        m_anc, 1 + n_hard
                    )

                    v_idx = torch.cat((anc[:, None], hard_v[anc]), dim=1)
                    v_sel = v_tok[v_idx.reshape(-1)]
                    l_rep = (
                        l_tok[anc, None]
                        .expand(m_anc, 1 + n_hard, -1, -1)
                        .reshape(-1, l_tok.shape[1], l_tok.shape[2])
                    )
                    cos_l2v = (kv_u[v_idx] * kl_u[anc, None]).sum(-1) * 14.0
                    lg_l2v = cos_l2v + grounding.ctf.score_pairs(v_sel, l_rep).reshape(
                        m_anc, 1 + n_hard
                    )

                    zeros = torch.zeros((m_anc,), dtype=torch.long, device=device)
                    tgt = torch.zeros((m_anc, 1 + n_hard), device=device, dtype=lg_v2l.dtype)
                    tgt[:, 0] = 1.0
                    ce = 0.5 * (F.cross_entropy(lg_v2l, zeros) + F.cross_entropy(lg_l2v, zeros))
                    bce = 0.5 * (
                        F.binary_cross_entropy_with_logits(lg_v2l, tgt)
                        + F.binary_cross_entropy_with_logits(lg_l2v, tgt)
                    )
                    return ce + 0.35 * bce

                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    loss_va = ctf_listnet_loss(tv, ta, kv, ka, hard_a_for_v, hard_v_for_a)
                    loss_vt = ctf_listnet_loss(tv, tt, kv, kt, hard_t_for_v, hard_v_for_t)
                    loss = 0.65 * loss_va + 0.35 * loss_vt

                loss.backward()
                torch.nn.utils.clip_grad_norm_(ctf_params, 2.0)
                opt.step()
                ep_loss += float(loss.item())

            dt = time.perf_counter() - t0
            print(
                f"[Stage-2 OmniCTF] epoch {ep}/{epochs} ({dt / 60:.1f}m) loss={ep_loss / steps_per_epoch:.4f}",
                flush=True,
            )
    finally:
        prefetch.close()

    if save_fn is not None:
        save_fn()

    # Calibrate optimal CTF blend weight alpha strictly on DEV (alpha=0 = pure single_vec!)
    best_alpha, best_mean = 0.0, -1.0
    for alpha in (0.0, 0.15, 0.35, 0.60, 0.90, 1.25):
        dev_r = evaluate_retrieval_v5(
            grounding,
            dev_ds,
            device,
            eval_maxsim=False,
            eval_ctf=True,
            ctf_top_k=64,
            ctf_weight=alpha,
        )
        c = dev_r["omni_ctf"]
        mean_r1 = (
            c["audio_to_rgb"]["r1"]
            + c["rgb_to_audio"]["r1"]
            + c["text_to_rgb"]["r1"]
            + c["rgb_to_text"]["r1"]
        ) / 4.0
        print(
            f"[Stage-2 DEV alpha={alpha:.2f}] a2r={c['audio_to_rgb']['r1']} r2a={c['rgb_to_audio']['r1']} "
            f"t2r={c['text_to_rgb']['r1']} r2t={c['rgb_to_text']['r1']} mean={mean_r1:.2f}",
            flush=True,
        )
        if mean_r1 > best_mean:
            best_mean = mean_r1
            best_alpha = alpha

    for p in grounding.parameters():
        p.requires_grad_(True)
    return best_alpha


def train_grounding_v5(a):
    device = torch.device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_ds = OmniV5SpokenSplit(a.features, "train")
    dev_ds = OmniV5SpokenSplit(a.features, "dev")
    val_ds = OmniV5SpokenSplit(a.features, "val")
    flickr_ds = OmniV5SpokenSplit(a.features, "flickr", is_flickr=True)

    bundle = v3.load(a.base, device="cpu")
    omni_v5.attach_omni_v5(bundle.model)
    if a.resume is not None and a.resume.exists():
        print(f"Resuming OmniGroundingV5 weights from {a.resume}", flush=True)
        prev = omni_v5.load(a.resume, device="cpu")
        bundle.model.omni5.grounding.load_state_dict(
            prev.model.omni5.grounding.state_dict(), strict=True
        )
    grounding = bundle.model.omni5.grounding.to(device).train()

    # Stage 1 optimizes all grounding params EXCEPT ctf (trained in Stage 2 on hard negatives)
    stage1_params = [p for n, p in grounding.named_parameters() if not n.startswith("ctf.")]
    print(
        f"Training OmniGroundingV5 Stage-1 STRICTLY on SpokenCOCO train ({train_ds.n_images} imgs, "
        f"{train_ds.n_caps} triplets): {sum(p.numel() for p in stage1_params):,} stage1 params, "
        f"epochs={a.epochs}, batch={a.batch}, queue={a.queue_size}",
        flush=True,
    )

    steps_per_epoch = train_ds.n_images // a.batch
    total_steps = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(stage1_params, lr=a.lr, weight_decay=0.06, betas=(0.9, 0.98))

    def lr_scale(step: int) -> float:
        warm = min(140, total_steps // 12)
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    ema_state = {k: v.detach().clone() for k, v in grounding.state_dict().items()}
    ema_decay = 0.992
    mqueue = MomentumQueue(max(1, a.queue_size), grounding.cfg.ground_dim, device)
    best_dev = -1.0
    best_state = None
    step = 0
    t0 = time.perf_counter()
    prefetch = _FastBatchPrefetcher(train_ds, a.batch, a.seed, two_caps=True, workers=8)

    try:
        for epoch in range(1, a.epochs + 1):
            n_st = prefetch.start_epoch()
            ep_loss = 0.0
            for _ in range(n_st):
                step += 1
                sc = lr_scale(step)
                for pg in opt.param_groups:
                    pg["lr"] = a.lr * sc

                img_ids_c, vc, vp, tl, ts, al, am, at, mel_c = prefetch.next_batch()
                b = len(vc)
                img_ids_t = img_ids_c.to(device, non_blocking=True)
                vis_cls4 = vc.to(device, non_blocking=True).float()
                vis_p8 = vp.to(device, non_blocking=True).float()
                txt_lm = tl.to(device, non_blocking=True).float()
                txt_sq = ts.to(device, non_blocking=True).float()
                aud_lm = al.to(device, non_blocking=True).float()
                aud_mid = am.to(device, non_blocking=True).float()
                aud_top = at.to(device, non_blocking=True).float()
                mel_n = len(mel_c)
                mel_u8 = mel_c.to(device, non_blocking=True)

                # Modality feature dropout (strong regularizer for large 1024-d SSL features -> zero-shot Flickr8k!)
                vis_p8 = F.dropout(vis_p8, p=0.15, training=True)
                aud_mid = F.dropout(aud_mid, p=0.15, training=True)
                aud_top = F.dropout(aud_top, p=0.15, training=True)
                txt_sq = F.dropout(txt_sq, p=0.08, training=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
                ):
                    kv, sv, _ = grounding.encode_vision_feats(vis_cls4, vis_p8)
                    ka_all, sa_all, _ = grounding.encode_audio_feats(aud_lm, aud_mid, aud_top)
                    kt_all, st_all, _ = grounding.encode_text_feats(txt_lm, txt_sq)
                    ka1, ka2 = ka_all[:b], ka_all[b:]
                    sa1 = sa_all[:b]
                    kt1, kt2 = kt_all[:b], kt_all[b:]
                    st1 = st_all[:b]
                    km, sm = grounding.mel_enc(mel_u8)

                    scale = grounding.logit_scale.exp().clamp(1.0, 65.0)
                    mscale = grounding.maxsim_scale.exp().clamp(1.0, 50.0)
                    s_scale = grounding.siglip_scale.exp().clamp(1.0, 65.0)
                    s_bias = grounding.siglip_bias.clamp(-25.0, 0.0)

                    # Exact live large-batch InfoNCE (zero stale queue drift when queue_size == 0!)
                    qf = mqueue.filled if (a.queue_size > 0 and epoch >= 2) else 0
                    l_nce = (
                        queued_multipos_image_caption_infonce(
                            kv, kt1, kt2, img_ids_t, mqueue.vis, mqueue.txt, mqueue.ids, qf, scale
                        )
                        + queued_multipos_image_caption_infonce(
                            kv, ka1, ka2, img_ids_t, mqueue.vis, mqueue.aud, mqueue.ids, qf, scale
                        )
                        + symmetric_infonce(ka_all, kt_all, scale)
                    ) / 3.0

                    # Cross-speaker & paraphrase invariance
                    l_xspk = (
                        0.45 * symmetric_infonce(ka1, ka2, scale)
                        + 0.30 * symmetric_infonce(ka1, kt2, scale)
                        + 0.25 * symmetric_infonce(kt1, kt2, scale)
                    )

                    # Multi-positive SigLIP-2
                    l_sig = (
                        multipos_siglip2(kv, kt1, kt2, s_scale, s_bias)
                        + multipos_siglip2(kv, ka1, ka2, s_scale, s_bias)
                        + siglip2_loss(ka1, kt1, s_scale, s_bias)
                    ) / 3.0

                    # M=12 Slot MaxSim late-interaction contrastive loss (larger 512 batch!)
                    ms_n = min(512, b)
                    l_ms = (
                        maxsim_infonce(sv[:ms_n], st1[:ms_n], mscale)
                        + maxsim_infonce(sv[:ms_n], sa1[:ms_n], mscale)
                        + maxsim_infonce(sa1[:ms_n], st1[:ms_n], mscale)
                    ) / 3.0

                    # Online text -> audio relational distillation
                    with torch.no_grad():
                        t_logits_vr = (kt_all @ kv.T) * 18.0
                        p_t_vr = F.softmax(t_logits_vr, dim=-1)
                        p_t_rv = F.softmax(t_logits_vr.T, dim=-1)
                    a_logits_vr = (ka_all @ kv.T) * 18.0
                    l_distill = (
                        0.5
                        * (
                            F.kl_div(
                                F.log_softmax(a_logits_vr, dim=-1), p_t_vr, reduction="batchmean"
                            )
                            + F.kl_div(
                                F.log_softmax(a_logits_vr.T, dim=-1), p_t_rv, reduction="batchmean"
                            )
                        )
                        + (1.0 - (ka_all * kt_all.detach()).sum(-1)).mean()
                    )

                    # Universal 2-to-1 OmniFusion loss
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

                    # MelToOmniAudioV5 distillation
                    l_mel = (
                        (1.0 - (km * ka1[:mel_n].detach()).sum(-1)).mean()
                        + 0.5 * (1.0 - (sm * sa1[:mel_n].detach()).sum(-1)).mean()
                        + 0.35 * symmetric_infonce(km, kv[:mel_n].detach(), scale)
                        + 0.35 * symmetric_infonce(km, kt1[:mel_n].detach(), scale)
                    )

                    l_reg = (sigreg_loss(kv) + sigreg_loss(ka1) + sigreg_loss(kt1)) / 3.0

                    loss = (
                        1.20 * l_nce
                        + 0.45 * l_xspk
                        + 0.35 * l_sig
                        + 0.35 * l_ms
                        + 0.55 * l_distill
                        + 0.35 * l_fuse
                        + 0.40 * l_mel
                        + 0.03 * l_reg
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(stage1_params, 2.0)
                opt.step()

                # Enqueue only when momentum queue is explicitly enabled; always update EMA!
                if a.queue_size > 0:
                    mqueue.enqueue(kv.detach(), ka1.detach(), kt1.detach(), img_ids_t)
                with torch.no_grad():
                    d_cur = min(ema_decay, 1.0 - 1.0 / (step + 12.0))
                    for k_name, v_ten in grounding.state_dict().items():
                        if v_ten.is_floating_point():
                            ema_state[k_name].mul_(d_cur).add_(v_ten.detach(), alpha=1.0 - d_cur)
                        else:
                            ema_state[k_name].copy_(v_ten)
                ep_loss += float(loss.item())

            dt = time.perf_counter() - t0
            msg = f"[v5-S1] ep {epoch:2d}/{a.epochs} ({dt / 60:.1f}m) loss={ep_loss / steps_per_epoch:.4f} scale={grounding.logit_scale.exp().item():.1f}"
            if epoch % 3 == 0 or epoch == a.epochs or epoch == 1:
                live_backup = {k: v.detach().clone() for k, v in grounding.state_dict().items()}
                grounding.load_state_dict(ema_state, strict=True)
                dev_res = evaluate_retrieval_v5(
                    grounding, dev_ds, device, eval_maxsim=False, eval_ctf=False
                )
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
    finally:
        prefetch.close()

    # Restore best Stage-1 EMA checkpoint and IMMEDIATELY save S1 checkpoint safely!
    if best_state is not None:
        grounding.load_state_dict(best_state, strict=True)
    s1_path = a.out.with_name(a.out.stem + "_s1.pt")
    s1_sha = omni_v5.save(
        s1_path,
        bundle.model,
        a.base,
        meta={"grounding_v5_epochs": a.epochs, "best_dev_mean_r1": round(best_dev, 3)},
    )
    print(f"Saved Stage-1 grounding checkpoint safely: {s1_path} sha={s1_sha[:16]}", flush=True)

    # Stage 2: Train Residual OmniCTFReranker on top-23 hard negatives mined from B=1024!
    best_ctf_alpha = train_ctf_stage2(
        grounding,
        train_ds,
        dev_ds,
        device,
        epochs=a.ctf_epochs,
        batch=1024,
        n_hard=23,
        lr=3e-4,
        seed=a.seed,
        save_fn=lambda: omni_v5.save(
            a.out,
            bundle.model,
            a.base,
            meta={
                "grounding_v5_epochs": a.epochs,
                "ctf_epochs": a.ctf_epochs,
                "best_dev_mean_r1": round(best_dev, 3),
            },
        ),
    )

    sha = omni_v5.save(
        a.out,
        bundle.model,
        a.base,
        meta={
            "grounding_v5_epochs": a.epochs,
            "ctf_epochs": a.ctf_epochs,
            "ctf_alpha": best_ctf_alpha,
            "best_dev_mean_r1": round(best_dev, 3),
        },
    )
    print(
        f"Saved best v5 grounding+CTF checkpoint: {a.out} sha={sha[:16]} ctf_alpha={best_ctf_alpha}",
        flush=True,
    )

    val_res = evaluate_retrieval_v5(
        grounding,
        val_ds,
        device,
        eval_maxsim=True,
        eval_ctf=True,
        ctf_top_k=64,
        ctf_weight=best_ctf_alpha,
        eval_mel=True,
    )
    flk_res = evaluate_retrieval_v5(
        grounding,
        flickr_ds,
        device,
        eval_maxsim=True,
        eval_ctf=True,
        ctf_top_k=64,
        ctf_weight=best_ctf_alpha,
        eval_mel=True,
    )
    probe_res = evaluate_coco_probe_v5(
        grounding, train_ds, val_ds, spoken_data.SOURCE / spoken_data.ANNOTATIONS, device
    )
    summary = {
        "model": a.out.stem,
        "sha256": sha,
        "best_dev_mean_r1": round(best_dev, 2),
        "ctf_alpha": best_ctf_alpha,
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
    p.add_argument("--resume", type=Path)
    p.add_argument("--features", type=Path, default=Path("scratch/omni_v5_spoken"))
    p.add_argument("--out", type=Path, default=Path("models/multimodal/fiber_v5_grounding.pt"))
    p.add_argument(
        "--report", type=Path, default=Path("results/multimodal/omni_v5/grounding_report.json")
    )
    p.add_argument("--epochs", type=int, default=36)
    p.add_argument("--ctf-epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--queue-size", type=int, default=0)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_grounding_v5(p.parse_args())


if __name__ == "__main__":
    main()
