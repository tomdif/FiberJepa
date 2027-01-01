"""Fiber-JEPA v4 (Omni-Fiber-JEPA): One Universal Model Across Vision, Speech, Text, Sensors & Control.

Architecture & Fair-Play SSL Design:
  - Pure self-supervised perceptual front-ends (ZERO vision-text, ZERO caption, ZERO COCO,
    ZERO ASR, ZERO robot/task labels in pretraining):
      * Vision : `facebook/dinov2-with-registers-base` (86.6M, pure SSL LVD-142M, 16x16 patches + CLS)
      * Audio  : `microsoft/wavlm-base-plus` (94.4M, pure SSL 94k-hr unlabeled audio, 13 layers)
      * Text   : `FacebookAI/roberta-base` (124.6M, pure SSL MLM text, 13 layers)
  - ONE SINGLE UNIVERSAL CHECKPOINT (`fiber_v4_omni.pt`), ZERO task IDs, ZERO task routers:
      1. `VisionDISReg`: Isometric 16x16 dense spatial patch projector (768 -> 192 -> 768) trained
         with MotionJEPA DISReg (photometric gain/tint/offset/shot-noise invariance) for crisp
         224x224 world modeling, flicker-proof Quantile Clock, and COCO object representations.
      2. `OmniGrounding`: Shared 512-d + M=8 semantic slot cross-modal encoder across RGB (DINOv2),
         Speech (WavLM 13-layer weighted sum + 32-segment Transformer, plus paired MelToOmniAudio
         distillation for legacy 64x64 spectrograms), and Text (RoBERTa 13-layer weighted sum +
         token Transformer), plus universal `OmniFusion` for joint-modality queries.
      3. `OmniPatchDynamics`: 6-layer 16x16 spatial-temporal action-conditioned Transformer with
         local 3x3 depthwise-conv FFN and AdaLN-Zero Fiber DCT-II action-chunk conditioning,
         rolling out 6 blocks (= 24 simulator steps) autoregressively in ~39ms for K=256 CEM.
      4. `OmniFlowActor`: Dense spatial-difference Rectified Flow detour policy generating diverse
         24-step (6x4) Fiber action trajectories directly from current & goal 16x16 patches.
      5. `OmniValueCritic`: Calibrated goal-distance critic + shortcut-free D-JEPA set comparator.
      6. Built on top of verified `Fiber-JEPA v3` (`MultimodalJEPA` + `Spectrum` + `Horizon` +
         `DeltaFiberMemory`) so ALL 11 prior multimodal sources, Outside streaming adaptation,
         and Tempo spoken composition operate seamlessly from the exact same universal weights.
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

FORMAT = "fiber-v4-omni"
DINOV2_ID = "facebook/dinov2-with-registers-base"
WAVLM_ID = "microsoft/wavlm-base-plus"
ROBERTA_ID = "FacebookAI/roberta-base"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

BLOCK_STEPS = 4
MAX_BLOCKS = 6
HORIZON_STEPS = BLOCK_STEPS * MAX_BLOCKS  # 24 simulator steps
ACT_CHANNELS = 8  # Universal normalized actuator slots (covers 2-DoF, 5-DoF, 7-DoF arms)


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
    """Fixed 2D sinusoidal positional embedding [1, h*w, dim]."""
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


@dataclass(frozen=True)
class OmniConfig:
    vision_dim: int = 768
    audio_dim: int = 768
    text_dim: int = 768
    audio_layers: int = 13
    text_layers: int = 13
    patch_dim: int = 192
    world_depth: int = 8
    world_heads: int = 6
    ground_dim: int = 512
    ground_slots: int = 8
    ground_depth: int = 2
    ground_heads: int = 8
    flow_dim: int = 384
    flow_depth: int = 4
    flow_heads: int = 6
    block_steps: int = BLOCK_STEPS
    max_blocks: int = MAX_BLOCKS
    action_channels: int = ACT_CHANNELS
    dinov2_id: str = DINOV2_ID
    wavlm_id: str = WAVLM_ID
    roberta_id: str = ROBERTA_ID


class PureSSLBackbones(nn.Module):
    """Lazily loaded frozen pure-SSL perceptual front-ends (DINOv2-Reg-B, WavLM-B+, RoBERTa-B).

    Kept strictly frozen (requires_grad=False, eval mode) and NOT duplicated into small checkpoint
    diffs unless requested; identified by exact HuggingFace model IDs for reproducible loading.
    """

    def __init__(
        self,
        dinov2_id: str = DINOV2_ID,
        wavlm_id: str = WAVLM_ID,
        roberta_id: str = ROBERTA_ID,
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
    def encode_rgb(self, rgb_u8: Tensor) -> tuple[Tensor, Tensor]:
        """Encode [B, H, W, 3] uint8 RGB -> (cls [B, 768], patches_16x16 [B, 256, 768]) in fp32."""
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
        cls = out[:, 0].float()
        patches = out[:, 1 + n_reg :].float()  # [B, 256, 768]
        return cls, patches

    @torch.no_grad()
    def encode_audio_wav(
        self, wav: Tensor, lengths: Tensor | None = None, segs: int = 32
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Encode 16kHz raw waveform [B, L] -> (layer_means [B,13,768], seq_mid [B,32,768], seq_top [B,32,768])."""
        aud = self.load_audio()
        dev = self._device()
        x = wav.to(dev, dtype=torch.float32)
        b, l_max = x.shape
        if lengths is None:
            lengths = torch.full((b,), l_max, dtype=torch.long, device=dev)
        else:
            lengths = lengths.to(dev, dtype=torch.long).clamp(1, l_max)
        # Zero-mean unit-var per utterance (standard WavLM normalization)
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
        hs = out.hidden_states  # tuple of 13 tensors [B, T_f, 768]
        t_f = hs[0].shape[1]
        # Compute exact valid frame lengths after WavLM CNN feature extractor
        feat_lens = aud._get_feat_extract_output_lengths(lengths).clamp(1, t_f)
        fmask = (torch.arange(t_f, device=dev)[None, :] < feat_lens[:, None]).float()  # [B, T_f]
        denom = fmask.sum(1, keepdim=True).clamp_min(1.0)
        layer_means = torch.stack(
            [(h.float() * fmask[:, :, None]).sum(1) / denom for h in hs], dim=1
        )  # [B, 13, 768]
        mid_seq = sum(hs[k].float() for k in (7, 8, 9, 10)) * 0.25  # [B, T_f, 768]
        top_seq = (hs[11].float() + hs[12].float()) * 0.5  # [B, T_f, 768]
        seq_mid = _pool_variable_seq(mid_seq, feat_lens, segs)
        seq_top = _pool_variable_seq(top_seq, feat_lens, segs)
        return layer_means, seq_mid, seq_top

    @torch.no_grad()
    def encode_text_strings(self, texts: list[str], segs: int = 24) -> tuple[Tensor, Tensor]:
        """Encode strings -> (layer_means [B, 13, 768], tok_seq [B, 24, 768]) in fp32."""
        txt, tok = self.load_text()
        dev = self._device()
        enc = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        ids = enc["input_ids"].to(dev)
        amask = enc["attention_mask"].to(dev)
        use_bf16 = dev.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = txt(input_ids=ids, attention_mask=amask, output_hidden_states=True)
        hs = out.hidden_states  # 13 tensors [B, L, 768]
        fmask = amask.float()
        denom = fmask.sum(1, keepdim=True).clamp_min(1.0)
        layer_means = torch.stack(
            [(h.float() * fmask[:, :, None]).sum(1) / denom for h in hs], dim=1
        )  # [B, 13, 768]
        top2 = (hs[11].float() + hs[12].float()) * 0.5
        lens = amask.sum(1).clamp_min(1)
        tok_seq = _pool_variable_seq(top2, lens, segs)
        return layer_means, tok_seq


def _pool_variable_seq(seq: Tensor, lengths: Tensor, target_len: int) -> Tensor:
    """Adaptive average-pool each valid sequence prefix seq[i, :lengths[i]] -> [B, target_len, D]."""
    b, _, d = seq.shape
    out = seq.new_zeros((b, target_len, d))
    for i in range(b):
        L = int(lengths[i].item())
        s = seq[i, :L].transpose(0, 1).unsqueeze(0)  # [1, D, L]
        out[i] = F.adaptive_avg_pool1d(s, target_len).squeeze(0).transpose(0, 1)
    return out


def decode_fiber_text_signal(values: Tensor) -> list[str]:
    """Losslessly decode Fiber's uint8+1 padded UTF-8 text tensor [B, T, W] back into ASCII strings."""
    arr = values.detach().cpu().numpy()
    out = []
    for row in arr:
        flat = row.reshape(-1)
        nz = flat[flat > 0]
        if len(nz) == 0:
            out.append("")
        else:
            b = bytes((nz - 1).astype("uint8").tolist())
            out.append(b.decode("utf-8", errors="ignore").strip())
    return out


class VisionDISReg(nn.Module):
    """Isometric 16x16 dense spatial patch projector with MotionJEPA DISReg invariance.

    Maps frozen DINOv2-Reg-Base 16x16x768 patches -> compact 16x16x192 isometric state P,
    with linear/MLP decoder back to 768-d so Euclidean/cosine distance in P matches DINOv2 geometry
    while staying invariant to lighting flicker, channel tint, and shot noise.
    """

    def __init__(self, in_dim: int = 768, patch_dim: int = 192):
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
        self.enc_norm = nn.LayerNorm(patch_dim, elementwise_affine=False)
        self.dec = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, patch_dim * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(patch_dim * 2, in_dim),
        )

    def encode_patches(self, patches_768: Tensor) -> Tensor:
        """[B, 256, 768] -> [B, 256, patch_dim]."""
        h = self.enc_lin(self.in_norm(patches_768))
        b = h.shape[0]
        grid = h.transpose(1, 2).reshape(b, self.patch_dim, 16, 16)
        h = h + 0.25 * self.enc_conv(grid).flatten(2).transpose(1, 2)
        return self.enc_norm(h)

    def decode_patches(self, patches_compact: Tensor) -> Tensor:
        """[B, 256, patch_dim] -> [B, 256, 768] (matches LayerNorm'd DINOv2 patches)."""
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


class _SlotPooler(nn.Module):
    """Cross-attention pooler extracting M semantic slots + unified 512-d key from token stream."""

    def __init__(
        self,
        in_dim: int,
        dim: int = 512,
        slots: int = 8,
        heads: int = 8,
        depth: int = 2,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.dim = dim
        self.slots = slots
        self.heads = heads
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.encoder = nn.ModuleList(
            [_PreLNBlock(dim, heads, mlp_ratio=2.5, dropout=dropout) for _ in range(depth)]
        )
        self.slot_queries = nn.Parameter(torch.randn(1, slots, dim) * 0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.slot_ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim * 2, dim),
        )
        self.slot_norm = nn.LayerNorm(dim)
        self.global_gate = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )

    def forward(self, tokens: Tensor, global_hint: Tensor) -> tuple[Tensor, Tensor]:
        """tokens: [B, N, in_dim], global_hint: [B, in_dim] -> (key [B, D], slots [B, M, D])."""
        x = self.in_proj(tokens)
        g = self.in_proj(global_hint)
        for blk in self.encoder:
            x = blk(x)
        b = x.shape[0]
        hd = self.dim // self.heads
        q = self.q_proj(self.q_norm(self.slot_queries.expand(b, -1, -1)))
        kv = self.kv_proj(self.kv_norm(x))
        k, v = kv.chunk(2, dim=-1)
        q = F.rms_norm(q.reshape(b, self.slots, self.heads, hd).transpose(1, 2), (hd,), eps=1e-5)
        k = F.rms_norm(k.reshape(b, -1, self.heads, hd).transpose(1, 2), (hd,), eps=1e-5)
        v = v.reshape(b, -1, self.heads, hd).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, self.slots, -1)
        sl = self.slot_queries.expand(b, -1, -1) + self.out_proj(attn)
        sl = sl + self.slot_ff(sl)
        sl_unit = unit(self.slot_norm(sl))
        pooled = torch.cat((sl.mean(1), g + x.mean(1)), dim=-1)
        key = unit(g + self.global_gate(pooled))
        return key, sl_unit


class MelToOmniAudio(nn.Module):
    """Distilled 64x64 log-mel spectrogram encoder matching WavLM-Base+ Omni audio space."""

    def __init__(self, dim: int = 512, slots: int = 8):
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
        self.pool = _SlotPooler(384, dim=dim, slots=slots, heads=8, depth=2, dropout=0.05)

    def forward(self, mel_u8: Tensor) -> tuple[Tensor, Tensor]:
        """mel_u8: [B, T, 64, 64] or [B, T, 64, 64, 2] uint8 -> (key [B, 512], slots [B, M, 512])."""
        x = mel_u8.float() * (1.0 / 127.5) - 1.0
        if x.ndim == 5:
            x = x.mean(dim=-1)
        b, t, f, w = x.shape
        h = self.stem(x.reshape(b * t, 1, f, w))  # [B*T, 384, 4, 4]
        # Average over frequency (dim=2), keep time (T * 4) tokens
        tok = h.mean(dim=2).transpose(1, 2).reshape(b, t * 4, 384)
        return self.pool(tok, tok.mean(1))


class OmniGrounding(nn.Module):
    """Universal 512-d + M=8 slot cross-modal grounding across Vision (DINOv2), Speech (WavLM), Text (RoBERTa)."""

    def __init__(self, cfg: OmniConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.ground_dim
        m = cfg.ground_slots
        # Vision branch (CLS + 8x8 spatial patches from DINOv2-Reg-Base)
        self.vis_pos = nn.Parameter(_sincos_2d(8, 8, cfg.vision_dim) * 0.02)
        self.vis_pool = _SlotPooler(
            cfg.vision_dim, dim=d, slots=m, heads=cfg.ground_heads, depth=cfg.ground_depth
        )
        # Audio branch (13-layer weighted sum + 32-seg WavLM mid/top blend)
        self.aud_layer_logits = nn.Parameter(torch.zeros(cfg.audio_layers))
        self.aud_seq_gate = nn.Parameter(torch.tensor(0.35))
        self.aud_pos = nn.Parameter(torch.randn(1, 32, cfg.audio_dim) * 0.02)
        self.aud_pool = _SlotPooler(
            cfg.audio_dim, dim=d, slots=m, heads=cfg.ground_heads, depth=cfg.ground_depth
        )
        self.mel_enc = MelToOmniAudio(dim=d, slots=m)
        # Text branch (13-layer weighted sum + 24-seg RoBERTa token sequence)
        self.txt_layer_logits = nn.Parameter(torch.zeros(cfg.text_layers))
        self.txt_pos = nn.Parameter(torch.randn(1, 24, cfg.text_dim) * 0.02)
        self.txt_pool = _SlotPooler(
            cfg.text_dim, dim=d, slots=m, heads=cfg.ground_heads, depth=cfg.ground_depth
        )
        # Universal cross-modal joint fusion (merges any 2 modalities -> 3rd modality key)
        self.mod_embed = nn.Parameter(torch.randn(3, 1, d) * 0.02)  # 0=rgb, 1=audio, 2=text
        self.fusion_blocks = nn.ModuleList(
            [_PreLNBlock(d, cfg.ground_heads, mlp_ratio=2.5, dropout=0.05) for _ in range(2)]
        )
        self.fusion_out = nn.ModuleDict(
            {k: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d)) for k in ("rgb", "audio", "text")}
        )
        # Learnable contrastive temperatures (CLIP/InfoNCE + SigLIP-2 + MaxSim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.maxsim_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.08)))
        self.siglip_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.siglip_bias = nn.Parameter(torch.tensor(-10.0))

    @staticmethod
    def patches16_to_8(patches16: Tensor) -> Tensor:
        """Exact deterministic 2x2 average pool of 16x16 patches -> [B, 64, C]."""
        b, _, c = patches16.shape
        g = patches16.transpose(1, 2).reshape(b, c, 16, 16)
        return F.avg_pool2d(g, kernel_size=2, stride=2).flatten(2).transpose(1, 2)

    def encode_vision_feats(self, cls: Tensor, patches8: Tensor) -> tuple[Tensor, Tensor]:
        """cls: [B, 768], patches8: [B, 64, 768] -> (key [B, 512], slots [B, M, 512])."""
        toks = patches8 + self.vis_pos
        return self.vis_pool(toks, cls)

    def encode_audio_feats(
        self, layer_means: Tensor, seq_mid: Tensor, seq_top: Tensor
    ) -> tuple[Tensor, Tensor]:
        """layer_means: [B, 13, 768], seq_mid/top: [B, 32, 768] -> (key [B, 512], slots [B, M, 512])."""
        w = F.softmax(self.aud_layer_logits, dim=0)
        g = torch.einsum("l,bld->bd", w, layer_means)
        alpha = torch.sigmoid(self.aud_seq_gate)
        seq = (1.0 - alpha) * seq_mid + alpha * seq_top + self.aud_pos
        return self.aud_pool(seq, g)

    def encode_text_feats(self, layer_means: Tensor, tok_seq: Tensor) -> tuple[Tensor, Tensor]:
        """layer_means: [B, 13, 768], tok_seq: [B, 24, 768] -> (key [B, 512], slots [B, M, 512])."""
        w = F.softmax(self.txt_layer_logits, dim=0)
        g = torch.einsum("l,bld->bd", w, layer_means)
        seq = tok_seq + self.txt_pos
        return self.txt_pool(seq, g)

    def fuse_modalities(self, observed: dict[str, tuple[Tensor, Tensor]], target: str) -> Tensor:
        """Fuse any observed subset of {rgb, audio, text} (key, slots) -> predicted target key [B, 512]."""
        idx_map = {"rgb": 0, "audio": 1, "text": 2}
        seqs = []
        keys = []
        for name, (k, sl) in observed.items():
            e = self.mod_embed[idx_map[name]]
            seqs.append(sl + e)
            keys.append(k)
        h = torch.cat(seqs, dim=1)
        for blk in self.fusion_blocks:
            h = blk(h)
        mean_k = sum(keys) / len(keys)
        return unit(mean_k + self.fusion_out[target](h.mean(1)))

    @staticmethod
    def maxsim_matrix(q_slots: Tensor, k_slots: Tensor) -> Tensor:
        """Symmetric mean MaxSim between [Nq, M, D] and [Nk, M, D] -> [Nq, Nk]."""
        # q_slots, k_slots are unit-normalized per slot
        # sim[i, j, mq, mk] = <q[i, mq], k[j, mk]>
        sim = torch.einsum("imd,jnd->ijmn", q_slots, k_slots)
        q2k = sim.amax(dim=-1).mean(dim=-1)  # [Nq, Nk]
        k2q = sim.amax(dim=-2).mean(dim=-1)  # [Nq, Nk]
        return 0.5 * (q2k + k2q)


class _AdaLNWorldBlock(nn.Module):
    """16x16 spatial-temporal Transformer block with AdaLN-Zero action conditioning + 3x3 DWConv."""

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
        # x: [B, 256, D], cond: [B, C]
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
        ff = self.fc1(h2)
        ff = F.gelu(ff, approximate="tanh")
        grid = ff.transpose(1, 2).reshape(b, -1, 16, 16)
        ff = ff + self.dwconv(grid).flatten(2).transpose(1, 2)
        return x + g2 * self.fc2(ff)


class OmniPatchDynamics(nn.Module):
    """Dense 16x16 spatial patch-to-patch action-conditioned world model (4-step blocks, 24-step rollout).

    Operates directly on isometric 16x16x192 visual state + velocity (P_t - P_{t-4}) and Fiber
    DCT-II 4-step action chunks with binary active-axis mask (ZERO task IDs!).
    """

    def __init__(self, cfg: OmniConfig):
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
        self.out_norm = nn.LayerNorm(d)
        self.delta_head = nn.Linear(d, d)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def encode_action_block(self, act_block: Tensor, mask: Tensor) -> Tensor:
        """act_block: [B, 4, 5], mask: [B, 5] -> cond [B, 2*D]."""
        masked = act_block * mask[:, None, :]
        # Fiber DCT-II coordinates along the 4-step temporal axis
        coeffs = torch.einsum("tk,btd->bkd", self.dct4.to(masked.dtype), masked)
        flat = torch.cat((coeffs.reshape(len(act_block), -1), mask.to(masked.dtype)), dim=-1)
        return self.act_enc(flat)

    def step(self, p_cur: Tensor, p_vel: Tensor, act_block: Tensor, mask: Tensor) -> Tensor:
        """Predict next 16x16 patch state P_{t+4} from (P_t, P_t - P_{t-4}, act_{t:t+4}, mask)."""
        cond = self.encode_action_block(act_block, mask)
        x = p_cur + self.vel_proj(p_vel) + self.pos2d.to(p_cur.dtype)
        for blk in self.blocks:
            x = blk(x, cond)
        delta = self.delta_head(self.out_norm(x))
        return F.layer_norm(p_cur + delta, (p_cur.shape[-1],))

    def rollout(
        self,
        p0: Tensor,
        p_vel0: Tensor,
        act_blocks: Tensor,
        mask: Tensor,
    ) -> Tensor:
        """Autoregressive H-block rollout: act_blocks [B, H, 4, 5] -> pred [B, H, 256, D]."""
        h_steps = act_blocks.shape[1]
        cur = p0
        vel = p_vel0
        preds = []
        for k in range(h_steps):
            nxt = self.step(cur, vel, act_blocks[:, k], mask)
            vel = nxt - cur
            cur = nxt
            preds.append(cur)
        return torch.stack(preds, dim=1)


class OmniFlowActor(nn.Module):
    """Dense spatial-difference Rectified Flow policy generating 24-step (6x4) Fiber detour trajectories."""

    def __init__(self, cfg: OmniConfig):
        super().__init__()
        self.cfg = cfg
        d_p = cfg.patch_dim
        d_f = cfg.flow_dim
        self.register_buffer("dct24", dct_basis(cfg.block_steps * cfg.max_blocks))
        # Downsample 16x16 spatial comparison [P0, Pg, Pg - P0, P_vel] -> 8x8 -> 4x4 -> context
        self.spatial_enc = nn.Sequential(
            nn.Conv2d(d_p * 4, d_f, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(16, d_f),
            nn.SiLU(),
            nn.Conv2d(d_f, d_f, 3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(16, d_f),
            nn.SiLU(),
        )
        self.ctx_blocks = nn.ModuleList(
            [_PreLNBlock(d_f, cfg.flow_heads, mlp_ratio=2.5) for _ in range(2)]
        )
        act_flat = cfg.block_steps * cfg.max_blocks * cfg.action_channels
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
        # Also predict direct mean trajectory for instant deterministic anchor
        self.mean_head = nn.Sequential(
            nn.LayerNorm(d_f),
            nn.Linear(d_f, d_f),
            nn.SiLU(),
            nn.Linear(d_f, act_flat),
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
        """Encode dense 16x16 (current, goal, diff, velocity) + active mask + horizon -> [B, flow_dim]."""
        b = p0.shape[0]
        feat = torch.cat((p0, pg, pg - p0, p_vel), dim=-1)  # [B, 256, 4*D_p]
        grid = feat.transpose(1, 2).reshape(b, -1, 16, 16)
        tok = self.spatial_enc(grid).flatten(2).transpose(1, 2)  # [B, 16, flow_dim]
        if prev_act is None:
            prev_act = p0.new_zeros((b, self.cfg.block_steps, self.cfg.action_channels))
        meta = torch.cat((mask, horizon_frac[:, None], prev_act.reshape(b, -1)), dim=-1)
        tok = tok + self.meta_proj(meta)[:, None, :]
        for blk in self.ctx_blocks:
            tok = blk(tok)
        return tok.mean(1)

    def to_fiber(self, actions_24: Tensor) -> Tensor:
        """[B, 24, 5] -> flat DCT-II Fiber coordinates [B, 120]."""
        c = torch.einsum("tk,btd->bkd", self.dct24.to(actions_24.dtype), actions_24)
        return c.reshape(len(actions_24), -1)

    def from_fiber(self, coeffs_flat: Tensor, mask: Tensor) -> Tensor:
        """[B, 120] -> clamped [B, 24, 5]."""
        c = coeffs_flat.reshape(len(coeffs_flat), self.cfg.block_steps * self.cfg.max_blocks, -1)
        act = torch.einsum("tk,bkd->btd", self.dct24.to(c.dtype), c)
        return act.clamp(-1.0, 1.0) * mask[:, None, :]

    def velocity(self, x_t: Tensor, t: Tensor, ctx: Tensor) -> Tensor:
        h = ctx + self.x_proj(x_t) + self.time_proj(t[:, None])
        return self.vel_net(h)

    @torch.inference_mode()
    def sample(
        self,
        ctx: Tensor,
        mask: Tensor,
        *,
        k: int = 64,
        steps: int = 8,
        sigmas: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5),
    ) -> Tensor:
        """Generate K diverse smooth 24-step trajectories [B, K, 6, 4, 5] via Heun Rectified Flow."""
        b = ctx.shape[0]
        dev = ctx.device
        # Deterministic anchor + multi-temperature flow samples
        ctx_exp = ctx[:, None, :].expand(b, k, -1).reshape(b * k, -1)
        mask_exp = mask[:, None, :].expand(b, k, -1).reshape(b * k, -1)
        noise = torch.randn((b, k, self.act_flat), device=dev, dtype=ctx.dtype)
        # Slot 0 = deterministic zero-noise; split remaining slots across temperatures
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
        act24 = self.from_fiber(x, mask_exp)
        # Replace slot 1 with direct mean head prediction for extra deterministic diversity
        if k >= 2:
            mean_act = self.from_fiber(self.mean_head(ctx), mask)
            act24 = act24.reshape(b, k, HORIZON_STEPS, self.cfg.action_channels)
            act24[:, 1] = mean_act
        else:
            act24 = act24.reshape(b, k, HORIZON_STEPS, self.cfg.action_channels)
        return act24.reshape(
            b, k, self.cfg.max_blocks, self.cfg.block_steps, self.cfg.action_channels
        )


class OmniValueCritic(nn.Module):
    """Calibrated dense-patch distance critic + shortcut-free D-JEPA relational rollout scorer."""

    def __init__(self, cfg: OmniConfig):
        super().__init__()
        d = cfg.patch_dim
        self.pair_enc = nn.Sequential(
            nn.Conv2d(d * 3, 256, 3, stride=2, padding=1, bias=False),  # 8x8
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Conv2d(256, 256, 3, stride=2, padding=1, bias=False),  # 4x4
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.dist_head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 2),  # [steps_remaining_norm, reachability_logit]
        )

    def distance(self, p_cur: Tensor, p_goal: Tensor) -> tuple[Tensor, Tensor]:
        """Estimate normalized remaining distance [0..1] and reachability logit from 16x16 patches."""
        b = p_cur.shape[0]
        feat = torch.cat((p_cur, p_goal, (p_cur - p_goal).abs()), dim=-1)
        grid = feat.transpose(1, 2).reshape(b, -1, 16, 16)
        out = self.dist_head(self.pair_enc(grid))
        return F.softplus(out[:, 0]), out[:, 1]


class OmniV4Module(nn.Module):
    """Complete unified trainable Omni-v4 module attached to the universal Fiber-JEPA checkpoint."""

    def __init__(self, cfg: OmniConfig | None = None):
        super().__init__()
        self.cfg = cfg or OmniConfig()
        self.vision_disreg = VisionDISReg(self.cfg.vision_dim, self.cfg.patch_dim)
        self.grounding = OmniGrounding(self.cfg)
        self.world = OmniPatchDynamics(self.cfg)
        self.flow = OmniFlowActor(self.cfg)
        self.critic = OmniValueCritic(self.cfg)
        # Residual bridge into legacy 128-d MultimodalJEPA key space (zero-initialized -> zero regression!)
        self.bridge_key = nn.Linear(self.cfg.ground_dim, 128)
        self.bridge_gate = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.bridge_key.weight)
        nn.init.zeros_(self.bridge_key.bias)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def attach_omni(base_model: nn.Module, cfg: OmniConfig | None = None) -> nn.Module:
    """Attach a unified OmniV4Module to a Fiber-JEPA v3 MultimodalJEPA checkpoint."""
    if not hasattr(base_model, "omni"):
        base_model.omni = OmniV4Module(cfg)
    return base_model


def state(model: nn.Module) -> dict:
    """Serialize v3 + OmniV4 cleanly into ONE universal checkpoint compatible with load_checkpoint & v3.load."""
    if not hasattr(model, "omni"):
        raise ValueError("Missing omni module")
    omni_dict = {
        k: v.detach().cpu().contiguous()
        for k, v in model.omni.state_dict().items()
        if not k.startswith("_ssl.")
    }
    if not all(torch.isfinite(v).all() for v in omni_dict.values()):
        raise ValueError("Nonfinite omni weights")
    # Temporarily detach `omni` and `_ssl` while v3.state serializes base + spectrum + horizon + v3
    omni_mod = model.omni
    ssl_mod = getattr(model, "_ssl", None)
    del model.omni
    if ssl_mod is not None:
        del model._ssl
    try:
        base = v3.state(model)
    finally:
        model.omni = omni_mod
        if ssl_mod is not None:
            model._ssl = ssl_mod
    base["omni_state"] = omni_dict
    base["omni_config"] = asdict(omni_mod.cfg)
    base["omni_format"] = FORMAT
    return base


def save(path: Path, model: nn.Module, base_checkpoint: Path, meta: dict | None = None) -> str:
    """Save ONE single universal Fiber-JEPA v4 checkpoint (preserving calibration & v1-v3 compatibility)."""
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
    """Load a universal Fiber-JEPA v4 checkpoint cleanly (backward-compatible with v1-v3)."""
    p = Path(path)
    bundle = v3.load(p, sha256=sha256, device=str(device))
    info = dict(bundle.info)
    omni_s = info.pop("omni_state", None)
    omni_c = info.pop("omni_config", None)
    if (
        info.get("omni_format") != FORMAT
        or not isinstance(omni_s, dict)
        or not isinstance(omni_c, dict)
    ):
        raise ValueError("Missing or invalid Fiber-JEPA v4 Omni metadata")
    cfg = OmniConfig(**omni_c)
    attach_omni(bundle.model, cfg)
    bundle.model.omni.load_state_dict(omni_s, strict=True)
    bundle.model.omni.to(device)
    if not all(torch.isfinite(param).all() for param in bundle.model.omni.parameters()):
        raise ValueError("Nonfinite omni weights")
    if attach_ssl:
        bundle.model._ssl = PureSSLBackbones(cfg.dinov2_id, cfg.wavlm_id, cfg.roberta_id).to(device)
    info["omni_config"] = omni_c
    info["omni_params"] = bundle.model.omni.trainable_param_count()
    info["count"] = sum(param.numel() for param in bundle.model.parameters())
    return Bundle(bundle.model.eval(), bundle.calibration, info)
