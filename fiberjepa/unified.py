"""Unified Fiber-JEPA v2 checkpoint loader combining Spectrum + Horizon on one shared backbone.

Any Fiber-JEPA v2 checkpoint remains 100% backward-compatible with:
  - `fiber.multimodal.load_checkpoint(path)` (core 4.44M backbone)
  - `fiberjepa.spectrum.load(path)` (backbone + decoupled multi-slot scene geometry)
  - `fiberjepa.horizon.load(path)` (backbone + keypoints + rectified-flow fiber actor + critic)
  - `fiberjepa.unified.load(path)` (full unified Fiber-JEPA v2 with both modules attached)
"""

from __future__ import annotations

from torch import nn

from fiber.multimodal.inference import Bundle, load_checkpoint
from fiberjepa import horizon, spectrum


def state(model: nn.Module) -> dict:
    """Serialize shared backbone + Spectrum + Horizon cleanly into one compatible packet."""
    full = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    spec_dict = {}
    hor_dict = {}
    for k in list(full):
        if k.startswith("spectrum."):
            spec_dict[k.removeprefix("spectrum.")] = full.pop(k)
        elif k.startswith("horizon."):
            hor_dict[k.removeprefix("horizon.")] = full.pop(k)
    if not spec_dict or not hor_dict:
        raise ValueError("Unified Fiber-JEPA v2 requires both `spectrum` and `horizon` modules")
    s = model.spectrum
    h = model.horizon
    return dict(
        model=full,
        spectrum_state=spec_dict,
        spectrum_config=dict(
            width=s.width,
            heads=s.heads,
            slots=s.slots,
            dim=s.dim,
            fine_rgb=s.fine_rgb,
            depth=s.depth,
        ),
        spectrum_format=spectrum.FORMAT,
        horizon_state=hor_dict,
        horizon_config=dict(
            width=h.width,
            latent=h.latent,
            keypoints=h.keypoints,
            hidden=h.hidden,
            channels=h.channels,
        ),
        horizon_format=horizon.FORMAT,
    )


def load(path, *, sha256: str | None = None, device: str = "cpu") -> Bundle:
    core = load_checkpoint(path, sha256=sha256, device=device)
    info = dict(core.info)
    spec_s = info.pop("spectrum_state", None)
    spec_c = info.pop("spectrum_config", None)
    hor_s = info.pop("horizon_state", None)
    hor_c = info.pop("horizon_config", None)
    if (
        info.get("spectrum_format") != spectrum.FORMAT
        or info.get("horizon_format") != horizon.FORMAT
        or not isinstance(spec_s, dict)
        or not isinstance(hor_s, dict)
    ):
        raise ValueError("Missing or invalid unified Fiber-JEPA v2 metadata")
    with __import__("torch").random.fork_rng(devices=[]):
        model = spectrum.add(
            core.model,
            slots=int(spec_c["slots"]),
            dim=int(spec_c["dim"]),
            fine_rgb=bool(spec_c.get("fine_rgb", True)),
            depth=int(spec_c.get("depth", 2)),
        )
        model = horizon.add(model, keypoints=int(hor_c["keypoints"]), hidden=int(hor_c["hidden"]))
    model.spectrum.load_state_dict(spec_s, strict=True)
    model.horizon.load_state_dict(hor_s, strict=True)
    info["base_count"] = info["count"]
    info["count"] = sum(p.numel() for p in model.parameters())
    info["spectrum_config"] = spec_c
    info["horizon_config"] = hor_c
    return Bundle(model.eval(), core.calibration, info)
