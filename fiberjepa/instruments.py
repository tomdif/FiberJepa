"""Preserve instrument identity even when an entire reading drops out.

Only trained motor channels receive a calibrated fallback. The observation
encoder still sees that the input is absent.
"""

from __future__ import annotations

import torch

from . import kinematics
from .motor import Observation, strip


def preserve_layout(obs: Observation, width: int, estimate=None):
    """Use a separate layout for the command response and the latent evidence.

    An absent reading is replaced by its training mean in standardized
    coordinates unless an explicit alternative is supplied. Measured rows are
    kept exactly, including their original values and validity bits.
    """
    if type(width) is not int or not 1 <= width <= obs.touch.size(1):
        raise ValueError("Invalid contact schema")
    valid = torch.arange(obs.touch.size(1), device=obs.touch.device) < width
    keep = valid.expand_as(obs.contact)
    if (obs.contact & ~keep).any():
        raise ValueError("Unexpected measured channel")
    if estimate is None:
        x = torch.zeros_like(obs.touch)
    else:
        if (
            estimate.shape != (len(obs.touch), width)
            or estimate.device != obs.touch.device
            or estimate.dtype != obs.touch.dtype
            or not torch.isfinite(estimate).all()
        ):
            raise ValueError("Expected a standardized force estimate for each missing channel")
        x = strip(estimate)
    return obs._replace(touch=torch.where(obs.contact, obs.touch, x), contact=keep)


class System(kinematics.PredictiveSystem):
    """A drop-in wrapper of the frozen system with layout-aware missing contact."""

    def encode(self, schema, state, previous, *, touch=None, **kwargs):
        obs = super().encode(schema, state, previous, touch=touch, **kwargs)
        stats = self.calibration[schema].stats
        if touch is None and "touch" in stats:
            return preserve_layout(obs, len(stats["touch"][0]))
        return obs


def load_system(path, *, sha256, device="cpu"):
    base = kinematics.load_system(path, sha256=sha256, device=device)
    return System(base.world, base.motor, base.calibration).eval()
