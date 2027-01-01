"""Decoupled multi-slot scene geometry with 8x8 visual pyramid preserving fine 128-d space.

Exact wording (speech <-> text) and prior physical tasks continue to use the
backbone's full 128-d key from `embed(memory)`. Coarse semantic scene queries
read directly from `memory.slots` — augmented for RGB observations with a fine
8x8 spatial pyramid extracted from `Patches.stem[:11]` — via M learned queries
that coordinate through self-attention and cross-attention, producing M unit
vectors compared by symmetric MaxSim late interaction (or standard dot product
when M=1). Every modality is still encoded independently and cacheably from the
exact same 64x64 inputs without seeing any candidate item.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from fiber.multimodal.inference import Bundle, load_checkpoint
from fiber.multimodal.layers import Attention, parameter
from fiber.multimodal.signals import STREAMS, Memory, Signal

FORMAT = "fiber-spectrum-v2"
FIXED_SCALE = 1.0 / 0.07


def maxsim(a: Tensor, b: Tensor) -> Tensor:
    """Symmetric late-interaction similarity between [N, M, D] and [K, M, D] unit slots."""
    if a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:]:
        raise ValueError("Expected [N, M, D] and [K, M, D] slot tensors")
    n, m, d = a.shape
    k = b.shape[0]
    af, bf = a.float(), b.float()
    if m == 1:
        return af[:, 0] @ bf[:, 0].T
    dots = (af.reshape(n * m, d) @ bf.reshape(k * m, d).T).view(n, m, k, m)
    return 0.5 * (dots.amax(dim=-1).mean(dim=1) + dots.amax(dim=1).mean(dim=-1))


class _ConvBlock(nn.Module):
    """Compact grouped-residual 2D conv block matching Fiber's GroupNorm + SiLU style."""

    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, groups=4, bias=False),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 1, bias=False),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + 0.5 * self.net(x)


class _VisualPyramid(nn.Module):
    """Refine Patches.stem[:11] 8x8 feature map into 64 rich visual tokens."""

    def __init__(self, width: int):
        super().__init__()
        k = max(16, width // 4 // 8 * 8)
        in_ch = 2 * k
        self.proj = nn.Conv2d(in_ch, width, 3, padding=1, bias=False)
        self.blocks = nn.Sequential(_ConvBlock(width), _ConvBlock(width))
        self.norm = nn.LayerNorm(width)
        self.pos = parameter(1, 64, width, scale=0.05)

    def forward(self, model: nn.Module, rgb: Signal) -> Tensor:
        x = rgb.values
        # Use latest valid frame [B, H, W, 3]
        if x.ndim == 5:
            x = x[:, -1]
        img = x.permute(0, 3, 1, 2).contiguous().float() * (1.0 / 127.5) - 1.0
        feat = model.encoder.sensors.rgb.stem[:11](img)  # [B, 2*k, 8, 8]
        h = self.blocks(self.proj(feat))  # [B, width, 8, 8]
        tokens = h.flatten(2).transpose(1, 2)  # [B, 64, width]
        return self.norm(tokens) + self.pos


class _SlotBlock(nn.Module):
    """Cross-attention from scene queries to context tokens + self-attention + FFN."""

    def __init__(self, width: int, heads: int, self_attn: bool):
        super().__init__()
        self.norm_q = nn.LayerNorm(width)
        self.norm_ctx = nn.LayerNorm(width)
        self.cross = Attention(width, heads)
        self.has_self = self_attn
        if self_attn:
            self.norm_s = nn.LayerNorm(width)
            self.self_att = Attention(width, heads)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(2 * width, width),
        )

    def forward(self, q: Tensor, ctx: Tensor) -> Tensor:
        q = q + self.cross(self.norm_q(q), self.norm_ctx(ctx))
        if self.has_self:
            s = self.norm_s(q)
            q = q + self.self_att(s, s)
        return q + self.ff(q)


class Spectrum(nn.Module):
    """Decoupled multi-query scene readout with optional 8x8 visual pyramid."""

    def __init__(
        self,
        width: int = 192,
        heads: int = 6,
        slots: int = 4,
        dim: int = 64,
        fine_rgb: bool = True,
        depth: int = 2,
    ):
        super().__init__()
        if (
            any(type(v) is not int or v < 1 for v in (width, heads, slots, dim, depth))
            or width % heads != 0
        ):
            raise ValueError("Invalid Spectrum dimensions")
        self.width = width
        self.heads = heads
        self.slots = slots
        self.dim = dim
        self.fine_rgb = bool(fine_rgb)
        self.depth = depth

        self.queries = parameter(1, slots, width, scale=0.2)
        self.targets = nn.Embedding(len(STREAMS), width)
        nn.init.normal_(self.targets.weight, std=0.02)
        self.pyramid = _VisualPyramid(width) if self.fine_rgb else None
        self.blocks = nn.ModuleList([_SlotBlock(width, heads, slots > 1) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim, bias=False))

    def scale_exact(self) -> float:
        return FIXED_SCALE

    def scale_scene(self) -> float:
        return FIXED_SCALE

    def encode_rgb(self, model: nn.Module, rgb: Signal | None) -> Tensor | None:
        if not self.fine_rgb or rgb is None:
            return None
        return self.pyramid(model, rgb)

    def _attend(
        self, mem_slots: Tensor, fine_rgb: Tensor | None = None, target: str | None = None
    ) -> Tensor:
        if mem_slots.ndim != 3 or mem_slots.shape[-1] != self.width:
            raise ValueError("Expected [B, L, width] memory slots")
        b = mem_slots.shape[0]
        q = self.queries.expand(b, -1, -1)
        if target is not None:
            idx = STREAMS.index(target)
            q = q + self.targets.weight[idx][None, None, :]
        ctx = mem_slots if fine_rgb is None else torch.cat((mem_slots, fine_rgb), dim=1)
        for blk in self.blocks:
            q = blk(q, ctx)
        with torch.autocast(device_type=q.device.type, enabled=False):
            return F.normalize(self.out(q.float()), dim=-1, eps=1e-6)

    def key(self, memory: Memory, fine_rgb: Tensor | None = None) -> Tensor:
        """Encode an observation's own M scene slots [B, M, D]."""
        return self._attend(memory.slots, fine_rgb=fine_rgb, target=None)

    def predict(self, memory: Memory, target: str, fine_rgb: Tensor | None = None) -> Tensor:
        """Predict target sensor's M scene slots [B, M, D] from observed memory."""
        if target not in STREAMS:
            raise ValueError(f"Unknown stream {target}")
        return self._attend(memory.slots, fine_rgb=fine_rgb, target=target)


def observe_scene(model: nn.Module, signals: dict[str, Signal]) -> tuple[Memory, Tensor | None]:
    """Encode signals into shared backbone memory plus optional 8x8 fine RGB tokens."""
    mem = model.observe(signals, check=False)
    fine_rgb = model.spectrum.encode_rgb(model, signals.get("rgb"))
    return mem, fine_rgb


def add(
    model: nn.Module,
    *,
    slots: int = 4,
    dim: int = 64,
    fine_rgb: bool = True,
    depth: int = 2,
) -> nn.Module:
    if hasattr(model, "spectrum"):
        raise ValueError("Duplicate spectrum readout")
    cfg = model.config
    device = next(model.parameters()).device
    model.spectrum = Spectrum(
        cfg.width, cfg.heads, slots=slots, dim=dim, fine_rgb=fine_rgb, depth=depth
    ).to(device)
    return model


def state(model: nn.Module) -> dict:
    """Keep the ordinary backbone state_dict compatible with load_checkpoint()."""
    full = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    spec = {}
    for k in list(full):
        if k.startswith("spectrum."):
            spec[k.removeprefix("spectrum.")] = full.pop(k)
    if not spec or not all(torch.isfinite(v).all() for v in spec.values()):
        raise ValueError("Missing or nonfinite spectrum readout")
    s = model.spectrum
    return dict(
        model=full,
        spectrum_state=spec,
        spectrum_config=dict(
            width=s.width,
            heads=s.heads,
            slots=s.slots,
            dim=s.dim,
            fine_rgb=s.fine_rgb,
            depth=s.depth,
        ),
        spectrum_format=FORMAT,
    )


def load(path, *, sha256: str | None = None, device: str = "cpu") -> Bundle:
    core = load_checkpoint(path, sha256=sha256, device=device)
    info = dict(core.info)
    spec = info.pop("spectrum_state", None)
    cfg = info.pop("spectrum_config", None)
    if (
        info.get("spectrum_format") != FORMAT
        or not isinstance(spec, dict)
        or not isinstance(cfg, dict)
        or cfg.get("width") != core.model.config.width
        or cfg.get("heads") != core.model.config.heads
    ):
        raise ValueError("Missing or invalid spectrum checkpoint metadata")
    with torch.random.fork_rng(devices=[]):
        model = add(
            core.model,
            slots=int(cfg["slots"]),
            dim=int(cfg["dim"]),
            fine_rgb=bool(cfg.get("fine_rgb", True)),
            depth=int(cfg.get("depth", 2)),
        )
    model.spectrum.load_state_dict(spec, strict=True)
    if not all(torch.isfinite(p).all() for p in model.spectrum.parameters()):
        raise ValueError("Nonfinite spectrum weights")
    info["base_count"] = info["count"]
    info["count"] = sum(p.numel() for p in model.parameters())
    info["spectrum_config"] = cfg
    return Bundle(model.eval(), core.calibration, info)
