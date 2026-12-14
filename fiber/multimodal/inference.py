"""Load one public, optimizer-free checkpoint and apply its sensor calibration."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from .model import Config, FiberJEPA


@dataclass(frozen=True)
class Calibration:
    """Training measurements only. Select by physical measurement convention.

    The model sees standardized values and availability bits. This conversion
    is kept outside the predictor so new units need no change to its weights.
    """

    stats: dict

    def _values(self, sensor, x):
        mean, std = self.stats[sensor]
        if x.shape[-1] != len(mean) or not x.is_floating_point():
            raise ValueError("Wrong sensor dimension or units")
        return x.new_tensor(mean), x.new_tensor(std)

    def normalize(self, sensor, x):
        mean, std = self._values(sensor, x)
        return (x - mean) / std

    def native(self, sensor, x):
        mean, std = self._values(sensor, x)
        return mean + x * std


@dataclass(frozen=True)
class Bundle:
    model: FiberJEPA
    calibration: dict[str, Calibration]
    info: dict


def load_checkpoint(path, *, device="cpu", sha256=None) -> Bundle:
    """Check a downloaded checkpoint before use. Pass the digest from the release manifest."""
    path = Path(path)
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
        if sha256 is not None and sha256 != actual:
            raise ValueError("Wrong checkpoint digest")
        f.seek(0)
        packet = torch.load(f, map_location="cpu", weights_only=True)
    if not isinstance(packet, dict) or packet.get("format") != "fiber-multimodal-v1":
        raise ValueError("Unsupported checkpoint format")
    if packet["step"] + 1 != packet["steps"]:
        raise ValueError("Training incomplete")
    weights = packet.pop("model")
    if not all(torch.is_tensor(x) and torch.isfinite(x).all() for x in weights.values()):
        raise ValueError("Nonfinite checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = FiberJEPA(Config(**packet["config"]))
    if sum(p.numel() for p in model.parameters()) != packet["count"]:
        raise ValueError("Wrong parameter count")
    model.load_state_dict(weights, strict=True)
    model.eval().to(device)
    norms = {name: Calibration(v) for name, v in packet.pop("normalization").items()}
    return Bundle(model, norms, dict(packet, sha256=actual))
