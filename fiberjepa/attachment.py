"""Load a compact predictor of the motion of a selected object during a camera gap."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from .coupling import Coupling


def load(path, *, sha256: str):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError("Object-motion weight digest changed")
        f.seek(0)
        record = torch.load(f, map_location="cpu", weights_only=True)
    if not isinstance(record, dict) or record.get("format") != "fiber-coupling-v1":
        raise ValueError("Expected object-motion weights")
    with torch.random.fork_rng(devices=[]):
        model = Coupling()
    model.load_state_dict(record["weights"], strict=True)
    if record["parameters"] != sum(w.numel() for w in model.parameters()) or not all(
        torch.isfinite(w).all() for w in model.parameters()
    ):
        raise ValueError("Invalid object-motion weights")
    return model.eval(), {k: v for k, v in record.items() if k != "weights"}
