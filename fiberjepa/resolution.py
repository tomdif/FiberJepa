"""A single learned geometry for coarser questions about any two views.

The fine query retains its full embedding. A coarse query compares points
after the same learned linear projection and unit normalization on both
sides. No input identity or pair information enters the transform.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from fiber.multimodal.inference import Bundle, load_checkpoint


class Resolution(nn.Module):
    def __init__(self, width=128, rank=64):
        super().__init__()
        if type(width) is not int or type(rank) is not int or not 1 <= rank < width:
            raise ValueError("Invalid projection dimensions")
        self.weight = nn.Parameter(torch.empty(rank, width))
        nn.init.orthogonal_(self.weight, gain=0.4)

    def forward(self, x):
        if x.ndim < 1 or x.shape[-1] != self.weight.shape[1] or not x.is_floating_point():
            raise ValueError("Expected latent coordinates")
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.normalize(F.linear(x.float(), self.weight.float()), dim=-1, eps=1e-8)


def add(model, rank=64):
    if hasattr(model, "coarse"):
        raise ValueError("Duplicate readout")
    model.coarse = Resolution(model.config.latent, rank).to(next(model.parameters()).device)
    return model


def state(model):
    """Keep the ordinary backbone format readable by the forecast interface."""
    base = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    matrix = base.pop("coarse.weight")
    if not torch.isfinite(matrix).all():
        raise ValueError("Nonfinite readout")
    return dict(model=base, scene_projection=matrix, scene_format="fiber-resolution-v1")


def load(path, *, sha256=None, device="cpu"):
    core = load_checkpoint(path, sha256=sha256, device=device)
    info = dict(core.info)
    matrix = info.pop("scene_projection", None)
    if (
        info.get("scene_format") != "fiber-resolution-v1"
        or not isinstance(matrix, torch.Tensor)
        or matrix.dtype != torch.float32
        or matrix.ndim != 2
        or matrix.shape[1] != core.model.config.latent
        or not torch.isfinite(matrix).all()
    ):
        raise ValueError("Missing or invalid scene transform")
    with torch.random.fork_rng(devices=[]):
        model = add(core.model, matrix.shape[0])
    model.coarse.load_state_dict({"weight": matrix}, strict=True)
    info["base_count"] = info["count"]
    info["count"] = sum(q.numel() for q in model.parameters())
    if info["count"] != info["base_count"] + matrix.numel():
        raise ValueError("Inconsistent model size")
    return Bundle(model.eval(), core.calibration, info)
