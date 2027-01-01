"""Fiber-JEPA v5 (Omni-Fiber-JEPA v5): Frontier Universal JEPA Across Vision, Speech, Text, Sensors & Control.

Architecture & 100% Fair-Play Pure-SSL Design:
  - Pure self-supervised perceptual front-ends (ZERO CLIP, ZERO vision-text, ZERO caption,
    ZERO COCO, ZERO ASR, ZERO robot/task label pretraining):
      * Vision : `facebook/dinov2-with-registers-large` (304M, pure SSL LVD-142M, 1024-d, 24 layers)
      * Audio  : `microsoft/wavlm-large` (316M, pure SSL 94k-hr unlabeled audio, 1024-d, 25 states)
      * Text   : `FacebookAI/roberta-large` (355M, pure SSL MLM text, 1024-d, 25 states)
  - ONE SINGLE UNIVERSAL CHECKPOINT (`fiber_v5_omni.pt`), ZERO task IDs, ZERO task routers:
      1. `VisionDISRegV5`: Manifold-locked (`elementwise_affine=False`) isometric 16x16 dense patch
         projector (1024 -> 256 -> 1024) trained with MotionJEPA DISReg (heavy lighting flicker,
         tint, offset, shot noise, and 64->224 resolution invariance).
      2. `OmniPatchDynamicsV5`: 10-layer 16x16x256 AdaLN-Zero + 3x3 DWConv spatial-temporal world
         model with TWIN EPISTEMIC ENSEMBLE HEADS (`head_a`, `head_b`) supporting 8-block (32-step)
         autoregressive rollouts + native epistemic uncertainty `||pred_a - pred_b||^2` preventing
         CEM exploitation of OOD hallucinations.
      3. `OmniFlowActorV5`: 32-step (8x4) dense spatial-difference Rectified Flow detour policy
         generating curved multi-step Fiber DCT-II trajectories + deterministic mean anchor.
      4. `OmniValueCriticV5`: Calibrated dense 16x16 goal-distance (0..32 steps) & reachability critic.
      5. `OmniGroundingV5` + `OmniCTF`: Multi-layer DINOv2-Large (4 CLS + 8x8 multi-layer patches) +
         WavLM-Large (25-layer weighted sum + 48-seg sequence) + RoBERTa-Large (25-layer + 32-seg)
         -> 512-d keys + M=12 semantic slots + universal Coarse-to-Fine (`OmniCTF`) cross-attention
         fine-grained matcher for top-64 reranking + `OmniFusionV5` + `MelToOmniAudioV5`.
      6. `OmniSensorNetV5` + `MultiScaleDeltaMemory`: Multi-scale temporal-conv + FFT spectral
         numeric/IMU encoder (for WISDM/robot sensors) + native fast/slow dual-timescale RLS
         fast-weight memory (for Outside streaming adaptation).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiber.multimodal.inference import Bundle
from fiber.multimodal.model import unit
from fiberjepa import v3

FORMAT = "fiber-v5-omni"
DINOV2_L_ID = "facebook/dinov2-with-registers-large"
WAVLM_L_ID = "microsoft/wavlm-large"
ROBERTA_L_ID = "FacebookAI/roberta-large"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BLOCK_STEPS = 4
MAX_BLOCKS = 8  # 32 simulator steps!
HORIZON_STEPS = BLOCK_STEPS * MAX_BLOCKS  # 32
ACT_CHANNELS = 8  # Universal normalized actuator space (2-DoF, 5-DoF, 7-DoF arms)


def dct_basis(steps: int, device: torch.device | None = None) -> Tensor:
    """Orthonormal DCT-II matrix [steps, steps] for Fiber action coordinates."""
    n = torch.arange(steps, dtype=torch.float32, device=device)
    k = torch.arange(steps, dtype=torch.float32, device=device)
    mat = torch.cos(math.pi / steps * (n[:, None] + 0.5) * k[None, :])
    mat[:, 0] *= math.sqrt(1.0 / steps)
    if steps > 1:
        mat[:, 1:] *= math.sqrt(2.0 / steps)
    return mat


def _sincos_2d(h: int, w: int, dim: int) -> Tensor:
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.exp(torch.arange(quarter, dtype=torch.float32) * (-math.log(10000.0) / quarter))
    yy, xx = torch.meshgrid(
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        indexing="ij",
    )
    ey = yy.reshape(-1, 1) * omega[None, :]
    ex = xx.reshape(-1, 1) * omega[None, :]
    return torch.cat((ey.sin(), ey.cos(), ex.sin(), ex.cos()), dim=-1).unsqueeze(0)


def _pool_variable_seq(seq: Tensor, lengths: Tensor, target_len: int) -> Tensor:
    b, _, d = seq.shape
    out = seq.new_zeros((b, target_len, d))
    for i in range(b):
        L = int(lengths[i].item())
        s = seq[i, :L].transpose(0, 1).unsqueeze(0)
        out[i] = F.adaptive_avg_pool1d(s, target_len).squeeze(0).transpose(0, 1)
    return out


@dataclass(frozen=True)
class OmniV5Config:
    vision_dim: int = 1024
    vision_cls_layers: int = 4  # layers (12, 16, 20, 24)
    audio_dim: int = 1024
    audio_layers: int = 25
    audio_segs: int = 48
    text_dim: int = 1024
    text_layers: int = 25
    text_segs: int = 32
    patch_dim: int = 256
    world_depth: int = 10
    world_heads: int = 8
    ground_dim: int = 512
    ground_slots: int = 12
    ground_depth: int = 3
    ground_heads: int = 8
    ctf_dim: int = 384
    ctf_depth: int = 3
    ctf_heads: int = 6
    flow_dim: int = 512
    flow_depth: int = 3
    flow_heads: int = 8
    block_steps: int = BLOCK_STEPS
    max_blocks: int = MAX_BLOCKS
    action_channels: int = ACT_CHANNELS
    dinov2_id: str = DINOV2_L_ID
    wavlm_id: str = WAVLM_L_ID
    roberta_id: str = ROBERTA_L_ID


class PureSSLLargeBackbones(nn.Module):
    """Lazily loaded pure-SSL Large perceptual front-ends (DINOv2-Reg-L, WavLM-L, RoBERTa-L)."""

    def __init__(
        self,
        dinov2_id: str = DINOV2_L_ID,
        wavlm_id: str = WAVLM_L_ID,
        roberta_id: str = ROBERTA_L_ID,
    ):
        super().__init__()
        self.dinov2_id = dinov2_id
        self.wavlm_id = wavlm_id
        self.roberta_id = roberta_id
        self._vision = None
        self._audio = None
        self._text = None
        self._tokenizer = None
        self.register_buffer(
            "img_mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        )

    def _device(self) -> torch.device:
        return self.img_mean.device

    def load_vision(self):
        if self._vision is None:
            from transformers import AutoModel

            m = AutoModel.from_pretrained(self.dinov2_id).to(self._device()).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._vision = m
        return self._vision

    def load_audio(self):
        if self._audio is None:
            from transformers import AutoModel

            m = AutoModel.from_pretrained(self.wavlm_id).to(self._device()).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._audio = m
        return self._audio

    def load_text(self):
        if self._text is None:
            from transformers import AutoModel, AutoTokenizer

            m = AutoModel.from_pretrained(self.roberta_id).to(self._device()).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._text = m
            self._tokenizer = AutoTokenizer.from_pretrained(self.roberta_id)
        return self._text, self._tokenizer

    @torch.no_grad()
    def encode_rgb_world(self, rgb_u8: Tensor) -> tuple[Tensor, Tensor]:
        """Fast single-pass encode for world modeling & clock: (cls [B, 1024], patches_16x16 [B, 256, 1024])."""
        vis = self.load_vision()
        dev = self._device()
        x = rgb_u8.to(dev, non_blocking=True)
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        x = x.float() * (1.0 / 255.0)
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.img_mean) / self.img_std
        use_bf16 = dev.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = vis(pixel_values=x).last_hidden_state
        n_reg = int(getattr(vis.config, "num_register_tokens", 0))
        return out[:, 0].float(), out[:, 1 + n_reg :].float()

    @torch.no_grad()
    def encode_rgb_multilayer(self, rgb_u8: Tensor) -> tuple[Tensor, Tensor]:
        """Multi-layer encode for semantic grounding: (cls4 [B, 4, 1024], patches8_ml [B, 64, 1024])."""
        vis = self.load_vision()
        dev = self._device()
        x = rgb_u8.to(dev, non_blocking=True)
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)
        x = x.float() * (1.0 / 255.0)
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        x = (x - self.img_mean) / self.img_std
        use_bf16 = dev.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = vis(pixel_values=x, output_hidden_states=True)
        hs = out.hidden_states  # 25 states [0..24]
        n_reg = int(getattr(vis.config, "num_register_tokens", 0))
        cls4 = torch.stack([hs[k][:, 0].float() for k in (12, 16, 20, 24)], dim=1)  # [B, 4, 1024]
        # Blend top semantic layers (20, 22, 23, 24) on 16x16 patches -> deterministic 8x8 avg pool
        p16 = sum(hs[k][:, 1 + n_reg :].float() for k in (20, 22, 23, 24)) * 0.25
        p8 = OmniGroundingV5.patches16_to_8(p16)
        return cls4, p8

    @torch.no_grad()
    def encode_audio_wav(
        self, wav: Tensor, lengths: Tensor | None = None, segs: int = 48
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode 16kHz raw waveform [B, L] -> (layer_means [B,25,1024], seq_mid [B,48,1024], seq_top [B,48,1024])."""
        aud = self.load_audio()
        dev = self._device()
        x = wav.to(dev, dtype=torch.float32)
        b, l_max = x.shape
        if lengths is None:
            lengths = torch.full((b,), l_max, dtype=torch.long, device=dev)
        else:
            lengths = lengths.to(dev, dtype=torch.long).clamp(1, l_max)
        mask_wav = torch.arange(l_max, device=dev)[None, :] < lengths[:, None]
        cnt = lengths.float().clamp_min(1.0)[:, None]
        mean = (x * mask_wav).sum(1, keepdim=True) / cnt
        var = (((x - mean) * mask_wav).square().sum(1, keepdim=True) / cnt).clamp_min(1e-7)
        x = ((x - mean) / var.sqrt()) * mask_wav
        use_bf16 = dev.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = aud(
                input_values=x,
                attention_mask=mask_wav.long(),
                output_hidden_states=True,
            )
        hs = out.hidden_states  # 25 tensors [B, T_f, 1024]
        t_f = hs[0].shape[1]
        feat_lens = aud._get_feat_extract_output_lengths(lengths).clamp(1, t_f)
        fmask = (torch.arange(t_f, device=dev)[None, :] < feat_lens[:, None]).float()
        denom = fmask.sum(1, keepdim=True).clamp_min(1.0)
        layer_means = torch.stack(
            [(h.float() * fmask[:, :, None]).sum(1) / denom for h in hs], dim=1
        )  # [B, 25, 1024]
        # WavLM-Large phonetic/lexical peak = layers 13..18, high semantic = layers 19..24
        mid_seq = sum(hs[k].float() for k in (13, 15, 17, 18)) * 0.25
        top_seq = sum(hs[k].float() for k in (20, 21, 22, 23)) * 0.25
        seq_mid = _pool_variable_seq(mid_seq, feat_lens, segs)
        seq_top = _pool_variable_seq(top_seq, feat_lens, segs)
        return layer_means, seq_mid, seq_top

    @torch.no_grad()
    def encode_text_strings(self, texts: list[str], segs: int = 32) -> tuple[Tensor, Tensor]:
        """Encode strings -> (layer_means [B, 25, 1024], tok_seq [B, 32, 1024])."""
        txt, tok = self.load_text()
        dev = self._device()
        enc = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        ids = enc["input_ids"].to(dev)
        amask = enc["attention_mask"].to(dev)
        use_bf16 = dev.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = txt(input_ids=ids, attention_mask=amask, output_hidden_states=True)
        hs = out.hidden_states  # 25 tensors [B, L, 1024]
        fmask = amask.float()
        denom = fmask.sum(1, keepdim=True).clamp_min(1.0)
        layer_means = torch.stack(
            [(h.float() * fmask[:, :, None]).sum(1) / denom for h in hs], dim=1
        )
        top_seq = sum(hs[k].float() for k in (21, 22, 23, 24)) * 0.25
        lens = amask.sum(1).clamp_min(1)
        tok_seq = _pool_variable_seq(top_seq, lens, segs)
        return layer_means, tok_seq


class VisionDISRegV5(nn.Module):
    """Manifold-locked isometric 16x16 dense spatial patch projector (1024 -> 256 -> 1024) + DISReg."""

    def __init__(self, in_dim: int = 1024, patch_dim: int = 256):
        super().__init__()
        self.in_dim = in_dim
        self.patch_dim = patch_dim
        self.in_norm = nn.LayerNorm(in_dim)
        self.enc_lin = nn.Linear(in_dim, patch_dim)
        self.enc_conv = nn.Sequential(
            nn.Conv2d(patch_dim, patch_dim, 3, padding=1, groups=patch_dim, bias=False),
            nn.GroupNorm(8, patch_dim),
            nn.SiLU(),
            nn.Conv2d(patch_dim, patch_dim, 1),
        )
        # Strictly affine-free unit-variance sphere -> zero scale cheating!
        self.enc_norm = nn.LayerNorm(patch_dim, elementwise_affine=False)
        self.dec = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, patch_dim * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(patch_dim * 2, in_dim),
        )

    def encode_patches(self, patches_1024: Tensor) -> Tensor:
        h = self.enc_lin(self.in_norm(patches_1024))
        b = h.shape[0]
        grid = h.transpose(1, 2).reshape(b, self.patch_dim, 16, 16)
        h = h + 0.25 * self.enc_conv(grid).flatten(2).transpose(1, 2)
        return self.enc_norm(h)

    def decode_patches(self, patches_compact: Tensor) -> Tensor:
        return self.dec(patches_compact)


class _PreLNBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 3.0, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        hd = d // self.heads
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = F.rms_norm(q, (hd,), eps=1e-5)
        k = F.rms_norm(k, (hd,), eps=1e-5)
        out = F.scaled_dot_product_attention(q, k, v)
        x = x + self.drop(self.proj(out.transpose(1, 2).reshape(b, n, d)))
        return x + self.ff(self.norm2(x))


class _CrossBlock(nn.Module):
    """Pre-LN cross-attention + FFN block for OmniCTF fine-grained patch-to-utterance matching."""

    def __init__(self, dim: int, heads: int, dropout: float = 0.05):
        super().__init__()
        self.heads = heads
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 3),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(dim * 3, dim),
            nn.Dropout(dropout),
        )

    def forward(self, q_in: Tensor, kv_in: Tensor) -> Tensor:
        b, nq, d = q_in.shape
        hd = d // self.heads
        q = self.q_proj(self.q_norm(q_in)).reshape(b, nq, self.heads, hd).transpose(1, 2)
        kv = self.kv_proj(self.kv_norm(kv_in))
        k, v = kv.chunk(2, dim=-1)
        k = k.reshape(b, -1, self.heads, hd).transpose(1, 2)
        v = v.reshape(b, -1, self.heads, hd).transpose(1, 2)
        q = F.rms_norm(q, (hd,), eps=1e-5)
        k = F.rms_norm(k, (hd,), eps=1e-5)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, nq, d)
        x = q_in + self.drop(self.out_proj(out))
        return x + self.ff(self.norm2(x))


class _SlotPoolerV5(nn.Module):
    """Deep cross-attention slot pooler returning (key [B, D], slots [B, M, D], seq_tokens [B, N, D])."""

    def __init__(
        self,
        in_dim: int,
        dim: int = 512,
        slots: int = 12,
        heads: int = 8,
        depth: int = 3,
        dropout: float = 0.06,
    ):
        super().__init__()
        self.dim = dim
        self.slots = slots
        self.heads = heads
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.g_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.encoder = nn.ModuleList(
            [_PreLNBlock(dim, heads, mlp_ratio=2.5, dropout=dropout) for _ in range(depth)]
        )
        self.slot_queries = nn.Parameter(torch.randn(1, slots, dim) * 0.02)
        self.slot_cross = _CrossBlock(dim, heads, dropout=dropout)
        self.slot_self = _PreLNBlock(dim, heads, mlp_ratio=2.0, dropout=dropout)
        self.slot_norm = nn.LayerNorm(dim)
        self.tok_norm = nn.LayerNorm(dim)
        self.global_gate = nn.Sequential(
            nn.LayerNorm(dim * 3),
            nn.Linear(dim * 3, dim * 2),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, tokens: Tensor, global_hint: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = self.in_proj(tokens)
        g = self.g_proj(global_hint)
        for blk in self.encoder:
            x = blk(x)
        b = x.shape[0]
        sl = self.slot_cross(self.slot_queries.expand(b, -1, -1), x)
        sl = self.slot_self(sl)
        sl_unit = unit(self.slot_norm(sl))
        pooled = torch.cat((sl.mean(1), x.mean(1), g), dim=-1)
        key = unit(g + self.global_gate(pooled))
        return key, sl_unit, self.tok_norm(x)


class OmniCTFReranker(nn.Module):
    """Universal Coarse-to-Fine bidirectional cross-modal matcher (FaST-VGS_CTF pattern).

    Scores fine-grained patch-to-utterance / patch-to-word alignment between ANY two modality
    token sequences `(seq_a [B, Na, 512], seq_b [B, Nb, 512])` -> scalar match logit [B].
    """

    def __init__(self, in_dim: int = 512, dim: int = 384, heads: int = 6, depth: int = 3):
        super().__init__()
        self.proj_a = nn.Linear(in_dim, dim)
        self.proj_b = nn.Linear(in_dim, dim)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.ab_blocks = nn.ModuleList(
            [_CrossBlock(dim, heads, dropout=0.05) for _ in range(depth)]
        )
        self.ba_blocks = nn.ModuleList(
            [_CrossBlock(dim, heads, dropout=0.05) for _ in range(depth)]
        )
        self.cls_cross = _CrossBlock(dim, heads, dropout=0.05)
        self.head = nn.Sequential(
            nn.LayerNorm(dim * 3), nn.Linear(dim * 3, dim), nn.GELU(), nn.Linear(dim, 1)
        )

    def score_pairs(self, seq_a: Tensor, seq_b: Tensor) -> Tensor:
        """Score aligned batch of pairs (seq_a[i], seq_b[i]) -> logits [B]."""
        ha = self.proj_a(seq_a)
        hb = self.proj_b(seq_b)
        for ba, bb in zip(self.ab_blocks, self.ba_blocks, strict=True):
            ha_n = ba(ha, hb)
            hb_n = bb(hb, ha)
            ha, hb = ha_n, hb_n
        c = self.cls_cross(
            self.cls_tok.expand(len(ha), -1, -1), torch.cat((ha, hb), dim=1)
        ).squeeze(1)
        feat = torch.cat((c, ha.mean(1), hb.mean(1)), dim=-1)
        return self.head(feat).squeeze(-1)


class MelToOmniAudioV5(nn.Module):
    """Distilled legacy 64x64 log-mel encoder matching WavLM-Large OmniV5 audio space."""

    def __init__(self, dim: int = 512, slots: int = 12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Conv2d(256, 384, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 384),
            nn.SiLU(),
        )
        self.pool = _SlotPoolerV5(384, dim=dim, slots=slots, heads=8, depth=2, dropout=0.05)

    def forward(self, mel_u8: Tensor) -> tuple[Tensor, Tensor]:
        x = mel_u8.float() * (1.0 / 127.5) - 1.0
        if x.ndim == 5:
            x = x.mean(dim=-1)
        b, t, f, w = x.shape
        h = self.stem(x.reshape(b * t, 1, f, w))
        tok = h.mean(dim=2).transpose(1, 2).reshape(b, t * 4, 384)
        k, sl, _ = self.pool(tok, tok.mean(1))
        return k, sl


class OmniGroundingV5(nn.Module):
    """Universal 512-d + M=12 slot + Coarse-to-Fine cross-modal grounding (DINOv2-L, WavLM-L, RoBERTa-L)."""

    def __init__(self, cfg: OmniV5Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.ground_dim
        m = cfg.ground_slots
        # Vision (4 multi-layer CLS + 8x8 multi-layer spatial patches from DINOv2-Reg-Large)
        self.vis_cls_logits = nn.Parameter(torch.zeros(cfg.vision_cls_layers))
        self.vis_pos = nn.Parameter(_sincos_2d(8, 8, cfg.vision_dim) * 0.02)
        self.vis_pool = _SlotPoolerV5(
            cfg.vision_dim, dim=d, slots=m, heads=cfg.ground_heads, depth=cfg.ground_depth
        )
        # Audio (25-layer weighted sum + 48-seg WavLM-Large mid/top blend)
        self.aud_layer_logits = nn.Parameter(torch.zeros(cfg.audio_layers))
        self.aud_seq_gate = nn.Parameter(torch.tensor(0.35))
        self.aud_pos = nn.Parameter(torch.randn(1, cfg.audio_segs, cfg.audio_dim) * 0.02)
        self.aud_pool = _SlotPoolerV5(
            cfg.audio_dim, dim=d, slots=m, heads=cfg.ground_heads, depth=cfg.ground_depth
        )
        self.mel_enc = MelToOmniAudioV5(dim=d, slots=m)
        # Text (25-layer weighted sum + 32-seg RoBERTa-Large token sequence)
        self.txt_layer_logits = nn.Parameter(torch.zeros(cfg.text_layers))
        self.txt_pos = nn.Parameter(torch.randn(1, cfg.text_segs, cfg.text_dim) * 0.02)
        self.txt_pool = _SlotPoolerV5(
            cfg.text_dim, dim=d, slots=m, heads=cfg.ground_heads, depth=cfg.ground_depth
        )
        # Universal Coarse-to-Fine Reranker (shared across rgb<->audio and rgb<->text!)
        self.ctf = OmniCTFReranker(
            in_dim=d, dim=cfg.ctf_dim, heads=cfg.ctf_heads, depth=cfg.ctf_depth
        )
        # Universal 2-to-1 modality fusion
        self.mod_embed = nn.Parameter(torch.randn(3, 1, d) * 0.02)
        self.fusion_blocks = nn.ModuleList(
            [_PreLNBlock(d, cfg.ground_heads, mlp_ratio=2.5, dropout=0.05) for _ in range(2)]
        )
        self.fusion_out = nn.ModuleDict(
            {k: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d)) for k in ("rgb", "audio", "text")}
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.maxsim_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.08)))
        self.siglip_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.siglip_bias = nn.Parameter(torch.tensor(-10.0))

    @staticmethod
    def patches16_to_8(patches16: Tensor) -> Tensor:
        b, _, c = patches16.shape
        g = patches16.transpose(1, 2).reshape(b, c, 16, 16)
        return F.avg_pool2d(g, kernel_size=2, stride=2).flatten(2).transpose(1, 2)

    def encode_vision_feats(self, cls4: Tensor, patches8: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        d = cls4.shape[-1]
        cls_n = F.layer_norm(cls4.float(), (d,)).to(cls4.dtype)
        p8_n = F.layer_norm(patches8.float(), (d,)).to(patches8.dtype)
        w = F.softmax(self.vis_cls_logits, dim=0)
        g = torch.einsum("l,bld->bd", w, cls_n)
        return self.vis_pool(p8_n + self.vis_pos, g)

    def encode_audio_feats(
        self, layer_means: Tensor, seq_mid: Tensor, seq_top: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        d = layer_means.shape[-1]
        lm_n = F.layer_norm(layer_means.float(), (d,)).to(layer_means.dtype)
        sm_n = F.layer_norm(seq_mid.float(), (d,)).to(seq_mid.dtype)
        st_n = F.layer_norm(seq_top.float(), (d,)).to(seq_top.dtype)
        w = F.softmax(self.aud_layer_logits, dim=0)
        g = torch.einsum("l,bld->bd", w, lm_n)
        alpha = torch.sigmoid(self.aud_seq_gate)
        seq = (1.0 - alpha) * sm_n + alpha * st_n + self.aud_pos
        return self.aud_pool(seq, g)

    def encode_text_feats(
        self, layer_means: Tensor, tok_seq: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        d = layer_means.shape[-1]
        lm_n = F.layer_norm(layer_means.float(), (d,)).to(layer_means.dtype)
        sq_n = F.layer_norm(tok_seq.float(), (d,)).to(tok_seq.dtype)
        w = F.softmax(self.txt_layer_logits, dim=0)
        g = torch.einsum("l,bld->bd", w, lm_n)
        return self.txt_pool(sq_n + self.txt_pos, g)

    def fuse_modalities(self, observed: dict[str, tuple[Tensor, Tensor]], target: str) -> Tensor:
        idx_map = {"rgb": 0, "audio": 1, "text": 2}
        seqs, keys = [], []
        for name, (k, sl) in observed.items():
            seqs.append(sl + self.mod_embed[idx_map[name]])
            keys.append(k)
        h = torch.cat(seqs, dim=1)
        for blk in self.fusion_blocks:
            h = blk(h)
        return unit((sum(keys) / len(keys)) + self.fusion_out[target](h.mean(1)))

    @staticmethod
    def maxsim_matrix(q_slots: Tensor, k_slots: Tensor) -> Tensor:
        sim = torch.einsum("imd,jnd->ijmn", q_slots, k_slots)
        return 0.5 * (sim.amax(dim=-1).mean(dim=-1) + sim.amax(dim=-2).mean(dim=-1))


class _AdaLNWorldBlock(nn.Module):
    def __init__(self, dim: int, heads: int, cond_dim: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = dim * 3
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        b, n, d = x.shape
        hd = d // self.heads
        s1, b1, g1, s2, b2, g2 = self.ada(cond).unsqueeze(1).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + s1) + b1
        qkv = self.qkv(h).reshape(b, n, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = F.rms_norm(q, (hd,), eps=1e-5)
        k = F.rms_norm(k, (hd,), eps=1e-5)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + g1 * self.proj(attn)

        h2 = self.norm2(x) * (1.0 + s2) + b2
        ff = F.gelu(self.fc1(h2), approximate="tanh")
        grid = ff.transpose(1, 2).reshape(b, -1, 16, 16)
        ff = ff + self.dwconv(grid).flatten(2).transpose(1, 2)
        return x + g2 * self.fc2(ff)


class OmniPatchDynamicsV5(nn.Module):
    """10-layer 16x16x256 dense patch world model with TWIN epistemic ensemble heads (up to 32 steps!)."""

    def __init__(self, cfg: OmniV5Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.patch_dim
        self.register_buffer("pos2d", _sincos_2d(16, 16, d))
        self.register_buffer("dct4", dct_basis(cfg.block_steps))
        self.vel_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        act_in = cfg.block_steps * cfg.action_channels + cfg.action_channels
        self.act_enc = nn.Sequential(
            nn.Linear(act_in, d * 2),
            nn.SiLU(),
            nn.Linear(d * 2, d * 2),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [_AdaLNWorldBlock(d, cfg.world_heads, d * 2) for _ in range(cfg.world_depth)]
        )
        # Twin independent epistemic readout heads (trained with independent dropout/bootstrap -> exact uncertainty!)
        self.head_a = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(approximate="tanh"),
            nn.Dropout(0.08),
            nn.Linear(d, d),
        )
        self.head_b = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(approximate="tanh"),
            nn.Dropout(0.08),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.head_a[-1].weight)
        nn.init.zeros_(self.head_a[-1].bias)
        nn.init.zeros_(self.head_b[-1].weight)
        nn.init.zeros_(self.head_b[-1].bias)

    def encode_action_block(self, act_block: Tensor, mask: Tensor) -> Tensor:
        masked = act_block * mask[:, None, :]
        coeffs = torch.einsum("tk,btd->bkd", self.dct4.to(masked.dtype), masked)
        flat = torch.cat((coeffs.reshape(len(act_block), -1), mask.to(masked.dtype)), dim=-1)
        return self.act_enc(flat)

    def step_twin(
        self, p_cur: Tensor, p_vel: Tensor, act_block: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return (pred_a, pred_b), each manifold-locked on the unit-variance patch sphere."""
        cond = self.encode_action_block(act_block, mask)
        x = p_cur + self.vel_proj(p_vel) + self.pos2d.to(p_cur.dtype)
        for blk in self.blocks:
            x = blk(x, cond)
        d = p_cur.shape[-1]
        pa = F.layer_norm(p_cur + self.head_a(x), (d,))
        pb = F.layer_norm(p_cur + self.head_b(x), (d,))
        return pa, pb

    def rollout_twin(
        self, p0: Tensor, p_vel0: Tensor, act_blocks: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Autoregressive H-block rollout -> (mean_preds [B,H,256,D], preds_a, preds_b)."""
        h_steps = act_blocks.shape[1]
        cur = p0
        vel = p_vel0
        ma_list, pa_list, pb_list = [], [], []
        for k in range(h_steps):
            pa, pb = self.step_twin(cur, vel, act_blocks[:, k], mask)
            pm = F.layer_norm(0.5 * (pa + pb), (cur.shape[-1],))
            vel = pm - cur
            cur = pm
            ma_list.append(pm)
            pa_list.append(pa)
            pb_list.append(pb)
        return torch.stack(ma_list, dim=1), torch.stack(pa_list, dim=1), torch.stack(pb_list, dim=1)


class OmniFlowActorV5(nn.Module):
    """32-step (8x4) dense spatial-difference Rectified Flow detour policy."""

    def __init__(self, cfg: OmniV5Config):
        super().__init__()
        self.cfg = cfg
        d_p = cfg.patch_dim
        d_f = cfg.flow_dim
        t_tot = cfg.block_steps * cfg.max_blocks  # 32
        self.t_tot = t_tot
        self.register_buffer("dct32", dct_basis(t_tot))
        self.spatial_enc = nn.Sequential(
            nn.Conv2d(d_p * 4, d_f, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(16, d_f),
            nn.SiLU(),
            nn.Conv2d(d_f, d_f, 3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(16, d_f),
            nn.SiLU(),
        )
        self.ctx_blocks = nn.ModuleList(
            [_PreLNBlock(d_f, cfg.flow_heads, mlp_ratio=2.5) for _ in range(cfg.flow_depth)]
        )
        act_flat = t_tot * cfg.action_channels
        self.act_flat = act_flat
        self.meta_proj = nn.Linear(
            cfg.action_channels + 1 + cfg.block_steps * cfg.action_channels, d_f
        )
        self.time_proj = nn.Sequential(nn.Linear(1, d_f), nn.SiLU(), nn.Linear(d_f, d_f))
        self.x_proj = nn.Linear(act_flat, d_f)
        self.vel_net = nn.Sequential(
            nn.LayerNorm(d_f),
            nn.Linear(d_f, d_f * 2),
            nn.SiLU(),
            nn.Linear(d_f * 2, d_f * 2),
            nn.SiLU(),
            nn.Linear(d_f * 2, act_flat),
        )
        self.mean_head = nn.Sequential(
            nn.LayerNorm(d_f), nn.Linear(d_f, d_f), nn.SiLU(), nn.Linear(d_f, act_flat)
        )

    def encode_context(
        self,
        p0: Tensor,
        pg: Tensor,
        p_vel: Tensor,
        mask: Tensor,
        horizon_frac: Tensor,
        prev_act: Tensor | None = None,
    ) -> Tensor:
        b = p0.shape[0]
        feat = torch.cat((p0, pg, pg - p0, p_vel), dim=-1)
        grid = feat.transpose(1, 2).reshape(b, -1, 16, 16)
        tok = self.spatial_enc(grid).flatten(2).transpose(1, 2)
        if prev_act is None:
            prev_act = p0.new_zeros((b, self.cfg.block_steps, self.cfg.action_channels))
        meta = torch.cat((mask, horizon_frac[:, None], prev_act.reshape(b, -1)), dim=-1)
        tok = tok + self.meta_proj(meta)[:, None, :]
        for blk in self.ctx_blocks:
            tok = blk(tok)
        return tok.mean(1)

    def to_fiber(self, actions_32: Tensor) -> Tensor:
        c = torch.einsum("tk,btd->bkd", self.dct32.to(actions_32.dtype), actions_32)
        return c.reshape(len(actions_32), -1)

    def from_fiber(self, coeffs_flat: Tensor, mask: Tensor) -> Tensor:
        c = coeffs_flat.reshape(len(coeffs_flat), self.t_tot, -1)
        act = torch.einsum("tk,bkd->btd", self.dct32.to(c.dtype), c)
        return act.clamp(-1.0, 1.0) * mask[:, None, :]

    def velocity(self, x_t: Tensor, t: Tensor, ctx: Tensor) -> Tensor:
        return self.vel_net(ctx + self.x_proj(x_t) + self.time_proj(t[:, None]))

    @torch.inference_mode()
    def sample(
        self,
        ctx: Tensor,
        mask: Tensor,
        *,
        k: int = 80,
        steps: int = 8,
        sigmas: tuple[float, ...] = (0.0, 0.45, 0.95, 1.55),
    ) -> Tensor:
        b = ctx.shape[0]
        dev = ctx.device
        ctx_exp = ctx[:, None, :].expand(b, k, -1).reshape(b * k, -1)
        mask_exp = mask[:, None, :].expand(b, k, -1).reshape(b * k, -1)
        noise = torch.randn((b, k, self.act_flat), device=dev, dtype=ctx.dtype)
        scales = torch.empty((k,), device=dev, dtype=ctx.dtype)
        scales[0] = 0.0
        if k > 1:
            rem = k - 1
            for idx in range(rem):
                scales[idx + 1] = sigmas[min(len(sigmas) - 1, 1 + (idx * (len(sigmas) - 1)) // rem)]
        x = (noise * scales[None, :, None]).reshape(b * k, -1)
        dt = 1.0 / steps
        for s in range(steps):
            t0 = torch.full((b * k,), s * dt, device=dev, dtype=ctx.dtype)
            v1 = self.velocity(x, t0, ctx_exp)
            x_e = x + dt * v1
            if s + 1 < steps:
                t1 = torch.full((b * k,), (s + 1) * dt, device=dev, dtype=ctx.dtype)
                v2 = self.velocity(x_e, t1, ctx_exp)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                x = x_e
        act32 = self.from_fiber(x, mask_exp).reshape(b, k, self.t_tot, self.cfg.action_channels)
        if k >= 2:
            act32[:, 1] = self.from_fiber(self.mean_head(ctx), mask)
        return act32.reshape(
            b, k, self.cfg.max_blocks, self.cfg.block_steps, self.cfg.action_channels
        )


class OmniValueCriticV5(nn.Module):
    """Calibrated dense 16x16 goal-distance (0..32 steps) & reachability critic."""

    def __init__(self, cfg: OmniV5Config):
        super().__init__()
        d = cfg.patch_dim
        self.pair_enc = nn.Sequential(
            nn.Conv2d(d * 3, 320, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 320),
            nn.SiLU(),
            nn.Conv2d(320, 320, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 320),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.dist_head = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, 160), nn.SiLU(), nn.Linear(160, 2)
        )

    def distance(self, p_cur: Tensor, p_goal: Tensor) -> tuple[Tensor, Tensor]:
        b = p_cur.shape[0]
        feat = torch.cat((p_cur, p_goal, (p_cur - p_goal).abs()), dim=-1)
        out = self.dist_head(self.pair_enc(feat.transpose(1, 2).reshape(b, -1, 16, 16)))
        return F.softplus(out[:, 0]), out[:, 1]


class OmniSensorNetV5(nn.Module):
    """Multi-scale 1D Temporal-Conv + Spectral FFT + Attention encoder for numeric/IMU/proprio streams.

    Handles arbitrary channel counts up to max_ch=16 (with binary channel mask) for WISDM IMU,
    robot proprioception, tactile force, and streaming Outside sensors.
    """

    def __init__(self, max_ch: int = 16, width: int = 256, out_dim: int = 512):
        super().__init__()
        self.max_ch = max_ch
        self.in_proj = nn.Conv1d(max_ch * 2, width, 1)  # [values, mask]
        self.conv_k3 = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=2, dilation=2),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.conv_k7 = nn.Sequential(
            nn.Conv1d(width, width, 7, padding=3),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=4, dilation=2),
            nn.GroupNorm(8, width),
            nn.SiLU(),
        )
        self.spec_mlp = nn.Sequential(
            nn.Linear(max_ch * 4, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width)
        )
        self.attn = _PreLNBlock(width, heads=8, mlp_ratio=2.0, dropout=0.10)
        self.out = nn.Sequential(
            nn.LayerNorm(width * 3),
            nn.Linear(width * 3, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, values: Tensor, ch_mask: Tensor | None = None) -> Tensor:
        """values: [B, T, C] (C <= 16) -> unit semantic key [B, 512]."""
        b, t, c = values.shape
        x = values.float()
        if c < self.max_ch:
            pad = x.new_zeros((b, t, self.max_ch - c))
            x = torch.cat((x, pad), dim=-1)
        if ch_mask is None:
            m = x.new_zeros((b, t, self.max_ch))
            m[:, :, :c] = 1.0
        else:
            m = ch_mask.float()
            if m.shape[-1] < self.max_ch:
                m = torch.cat((m, m.new_zeros((b, t, self.max_ch - m.shape[-1]))), dim=-1)
        x = x * m
        xc = torch.cat((x, m), dim=-1).transpose(1, 2)  # [B, 32, T]
        h = self.in_proj(xc)
        h = h + 0.5 * self.conv_k3(h) + 0.5 * self.conv_k7(h)
        ht = self.attn(h.transpose(1, 2))  # [B, T, W]
        # Spectral + statistical summary per channel (mean, std, low-freq energy, high-freq energy)
        ch_mean = x.mean(dim=1)
        ch_std = x.std(dim=1).clamp_min(1e-5)
        spec = torch.fft.rfft(x - ch_mean[:, None, :], dim=1).abs()  # [B, T//2+1, 16]
        mid = max(1, spec.shape[1] // 3)
        e_low = spec[:, :mid].mean(dim=1)
        e_hi = spec[:, mid:].mean(dim=1) if spec.shape[1] > mid else e_low
        s_feat = self.spec_mlp(torch.cat((ch_mean, ch_std, e_low, e_hi), dim=-1))
        feat = torch.cat((ht.mean(1), ht.amax(1), s_feat), dim=-1)
        return unit(self.out(feat))


class OmniGeomHeadV5(nn.Module):
    """Unsupervised 24-color spatial-moment geometric readout from 16x16x256 dense patches (zero labels/task IDs).

    Computes exact class-agnostic RGB spatial moments (mass, 2D centroid, 2x2 covariance, and 3rd-order
    complex rotational asymmetry E[(X+iY - center)^3]) over a 24-color palette fitted strictly on clean
    training frames, and predicts those 192 sub-pixel geometric coordinates from any 16x16x256 latent grid.
    """

    def __init__(self, patch_dim: int = 256, n_colors: int = 24, geom_dim: int = 192):
        super().__init__()
        self.n_colors = n_colors
        self.geom_dim = geom_dim
        self.register_buffer("palette", torch.zeros(n_colors, 3))
        self.register_buffer("calibrated", torch.tensor(False))
        axis = torch.linspace(-1.0, 1.0, 56)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        basis = torch.stack(
            (
                torch.ones_like(xx),
                xx,
                yy,
                xx * xx,
                yy * yy,
                xx * yy,
                xx**3 - 3 * xx * yy * yy,
                3 * xx * xx * yy - yy**3,
            ),
            dim=-1,
        )
        self.register_buffer("basis", basis.flatten(0, 1))
        self.register_buffer("pos2d", _sincos_2d(16, 16, patch_dim))
        self.conv = nn.Sequential(
            nn.Conv2d(patch_dim, 256, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Conv2d(256, 320, 3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(16, 320),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(320 * 16),
            nn.Linear(320 * 16, 512),
            nn.SiLU(),
            nn.Linear(512, geom_dim),
        )

    def set_palette(self, centers: Tensor):
        self.palette.copy_(centers.to(self.palette.device, dtype=torch.float32))
        self.calibrated.fill_(True)

    def is_calibrated(self) -> bool:
        return bool(self.calibrated.item())

    @torch.no_grad()
    def measure_rgb(self, rgb_u8: Tensor) -> Tensor:
        """Compute exact unsupervised 192-d 24-color spatial moments directly from [B, H, W, 3] RGB."""
        dev = self.palette.device
        x = rgb_u8.to(dev, dtype=torch.float32)
        if x.ndim == 4 and x.shape[-1] == 3:
            x = x.permute(0, 3, 1, 2)  # [B, 3, H, W]
        if x.shape[-2:] != (56, 56):
            x = F.adaptive_avg_pool2d(x, (56, 56))
        u = x.permute(0, 2, 3, 1).reshape(len(x), 56 * 56, 3) - 128.0
        c = self.palette - 128.0
        scores = 2.0 * (u @ c.T) - c.square().sum(1)
        masks = (scores / 160.0).softmax(-1)  # [B, 3136, 24]
        m = masks.transpose(1, 2) @ self.basis  # [B, 24, 8]
        mass = m[..., 0]
        weight = mass / (mass + 1.0)
        stats = m[..., 1:] / mass[..., None].clamp_min(1e-3)
        gx, gy, xx, yy, xy, r, im_v = stats.unbind(-1)
        vx = (xx - gx * gx).clamp_min(0.0)
        vy = (yy - gy * gy).clamp_min(0.0)
        cov = xy - gx * gy
        re = r - 3.0 * (gx * (xx - yy) - 2.0 * gy * xy) + 2.0 * (gx**3 - 3.0 * gx * gy * gy)
        im = im_v - 3.0 * (gy * (xx - yy) + 2.0 * gx * xy) + 2.0 * (3.0 * gx * gx * gy - gy**3)
        norm = (vx + vy + 0.005).pow(1.5)
        result = torch.stack(
            (
                mass.log1p() / 5.0,
                gx,
                gy,
                2.0 * vx,
                2.0 * vy,
                4.0 * cov,
                (re / norm).tanh(),
                (im / norm).tanh(),
            ),
            dim=-1,
        )
        return (result * weight[..., None]).flatten(1)  # [B, 192]

    def forward(self, p_grid: Tensor) -> Tensor:
        """Predict 192-d unsupervised spatial moments from dense [B, 256, D] patch grid."""
        b, _, d = p_grid.shape
        x = (p_grid + self.pos2d.to(p_grid.dtype)).transpose(1, 2).reshape(b, d, 16, 16)
        h = self.conv(x).flatten(1)
        return self.head(h)


class OmniV5Module(nn.Module):
    """Complete unified trainable Fiber-JEPA v5 module inside ONE universal checkpoint."""

    def __init__(self, cfg: OmniV5Config | None = None):
        super().__init__()
        self.cfg = cfg or OmniV5Config()
        self.vision_disreg = VisionDISRegV5(self.cfg.vision_dim, self.cfg.patch_dim)
        self.grounding = OmniGroundingV5(self.cfg)
        self.world = OmniPatchDynamicsV5(self.cfg)
        self.flow = OmniFlowActorV5(self.cfg)
        self.critic = OmniValueCriticV5(self.cfg)
        self.sensor = OmniSensorNetV5(max_ch=16, width=256, out_dim=self.cfg.ground_dim)
        self.geom = OmniGeomHeadV5(self.cfg.patch_dim, n_colors=24, geom_dim=192)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def attach_omni_v5(base_model: nn.Module, cfg: OmniV5Config | None = None) -> nn.Module:
    if not hasattr(base_model, "omni5"):
        base_model.omni5 = OmniV5Module(cfg)
    return base_model


def state(model: nn.Module) -> dict:
    if not hasattr(model, "omni5"):
        raise ValueError("Missing omni5 module")
    omni_dict = {
        k: v.detach().cpu().contiguous()
        for k, v in model.omni5.state_dict().items()
        if not k.startswith("_ssl.")
    }
    if not all(torch.isfinite(v).all() for v in omni_dict.values()):
        raise ValueError("Nonfinite omni5 weights")
    omni_mod = model.omni5
    ssl_mod = getattr(model, "_ssl", None)
    del model.omni5
    if ssl_mod is not None:
        del model._ssl
    try:
        base = v3.state(model)
    finally:
        model.omni5 = omni_mod
        if ssl_mod is not None:
            model._ssl = ssl_mod
    base["omni5_state"] = omni_dict
    base["omni5_config"] = asdict(omni_mod.cfg)
    base["omni5_format"] = FORMAT
    return base


def save(path: Path, model: nn.Module, base_checkpoint: Path, meta: dict | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    parts = state(model)
    payload = dict(raw)
    payload.update(parts)
    if meta:
        existing = dict(payload.get("meta", {})) if isinstance(payload.get("meta"), dict) else {}
        existing.update(meta)
        payload["meta"] = existing
    torch.save(payload, path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(
    path: Path | str,
    *,
    sha256: str | None = None,
    device: str | torch.device = "cpu",
    attach_ssl: bool = False,
) -> Bundle:
    p = Path(path)
    bundle = v3.load(p, sha256=sha256, device=str(device))
    info = dict(bundle.info)
    omni_s = info.pop("omni5_state", None)
    omni_c = info.pop("omni5_config", None)
    if (
        info.get("omni5_format") != FORMAT
        or not isinstance(omni_s, dict)
        or not isinstance(omni_c, dict)
    ):
        raise ValueError("Missing or invalid Fiber-JEPA v5 Omni metadata")
    cfg = OmniV5Config(**omni_c)
    attach_omni_v5(bundle.model, cfg)
    missing, unexpected = bundle.model.omni5.load_state_dict(omni_s, strict=False)
    if unexpected or any(not k.startswith("geom.") for k in missing):
        raise ValueError(f"OmniV5 state mismatch: missing={missing}, unexpected={unexpected}")
    bundle.model.omni5.to(device)
    if not all(torch.isfinite(param).all() for param in bundle.model.omni5.parameters()):
        raise ValueError("Nonfinite omni5 weights")
    if attach_ssl:
        bundle.model._ssl = PureSSLLargeBackbones(cfg.dinov2_id, cfg.wavlm_id, cfg.roberta_id).to(
            device
        )
    info["omni5_config"] = omni_c
    info["omni5_params"] = bundle.model.omni5.trainable_param_count()
    info["count"] = sum(param.numel() for param in bundle.model.parameters())
    return Bundle(bundle.model.eval(), bundle.calibration, info)
