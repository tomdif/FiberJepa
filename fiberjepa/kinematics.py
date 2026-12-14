"""One network for observation queries and ordered motor trajectories.

The motion interface expects state and touch in original sensor units.
Actions are never standardized. This module does not execute any commands.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn

from fiber.multimodal import Calibration, Config, FiberJEPA, Signal

from .motor import PAST, Motor, Observation, strip

FORMAT = "fiber-motor-v1"
HORIZON = 8
ACTUATORS = {"pusht": 2, "tworoom": 2, "reacher": 2, "cube": 5, "cria": 8, "libero": 7, "shear": 2}


class Trajectory(NamedTuple):
    state: Tensor
    visible: Tensor
    embedding: Tensor


class PredictiveSystem(nn.Module):
    """The world encoder and predictor remain accessible through `world`."""

    def __init__(self, world: FiberJEPA, motor: Motor, calibration: dict[str, Calibration]):
        super().__init__()
        self.world = world
        self.motor = motor
        self.calibration = calibration

    def encode(
        self,
        schema: str,
        state: Tensor,
        previous: Tensor,
        *,
        touch: Tensor | None = None,
        visible: Tensor | None = None,
        frame: Tensor | None = None,
        available: Tensor | None = None,
    ):
        """One measured state, optional contact and current RGB, two previous commands."""
        if schema not in ACTUATORS or schema not in self.calibration:
            raise ValueError("Missing actuator schema")
        if state.ndim != 2 or state.dtype != torch.float32 or not len(state):
            raise ValueError("Expected FP32 state [batch, channels]")
        b = len(state)
        if (
            previous.shape != (b, PAST, ACTUATORS[schema])
            or previous.device != state.device
            or previous.dtype != torch.float32
        ):
            raise ValueError("Wrong previous command shape, dtype or device")
        cal = self.calibration[schema]
        if visible is None:
            visible = torch.ones_like(state, dtype=torch.bool)
        if (
            visible.dtype != torch.bool
            or visible.shape != state.shape
            or visible.device != state.device
            or not visible.any(1).all()
        ):
            raise ValueError("Expected at least one measured state channel per row")
        x = cal.normalize("state", state).masked_fill(~visible, 0.0)
        history = {
            "state": Signal(x[:, None], channels=visible[:, None]),
            "action": Signal(previous, times=state.new_tensor([-2, -1])),
        }
        col = strip(x)
        force = torch.zeros_like(col)
        measured = torch.zeros_like(col, dtype=torch.bool)
        if touch is not None:
            if (
                "touch" not in cal.stats
                or touch.ndim != 2
                or len(touch) != b
                or touch.dtype != torch.float32
                or touch.device != x.device
            ):
                raise ValueError("Unexpected touch measurements")
            t = cal.normalize("touch", touch)
            history["touch"] = Signal.now(t)
            force, measured = strip(t), strip(torch.ones_like(t)).bool()
        if frame is not None:
            if (
                frame.shape != (b, 64, 64, 3)
                or frame.dtype != torch.uint8
                or frame.device != x.device
            ):
                raise ValueError("Expected RGB bytes [batch, 64, 64, 3]")
            if available is not None and available.shape != (b,):
                raise ValueError("Expected one presence flag per frame")
            history["rgb"] = Signal.now(frame, available)
        elif available is not None:
            raise ValueError("Camera flag without a frame")
        memory = self.world.observe(history)
        z = self.world.encoder.embed(memory)
        active = strip(torch.ones_like(previous[:, 0])).bool()
        return Observation(
            col, strip(visible.float()).bool(), force, measured, strip(previous), active, z
        )

    def forward(
        self, schema: str, state: Tensor, previous: Tensor, plan: Tensor, **readings
    ) -> Trajectory:
        """Predict each step from 1 through T. Unmeasured outputs are masked and zeroed."""
        if (
            schema not in ACTUATORS
            or state.ndim != 2
            or plan.ndim != 3
            or not 1 <= plan.size(1) <= HORIZON
            or plan.size(0) != len(state)
            or plan.size(-1) != ACTUATORS[schema]
            or plan.dtype != torch.float32
            or plan.device != state.device
            or not torch.isfinite(plan).all()
        ):
            raise ValueError("Expected finite FP32 commands [batch, 1 to 8, actuators]")
        v = self.encode(schema, state, previous, **readings)
        change, z = self.motor(v, plan)
        c = state.size(-1)
        seen = v.visible[:, :c]
        out = self.calibration[schema].native("state", v.state[:, None, :c] + change[:, :, :c])
        return Trajectory(out.masked_fill(~seen[:, None], 0), seen, z)


def load_system(path, *, sha256: str, device="cpu") -> PredictiveSystem:
    """Read a complete public system, checking the file before deserialization."""
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise ValueError("Wrong system digest")
        f.seek(0)
        data = torch.load(f, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("format") != FORMAT or data["mode"] != "joint":
        raise ValueError("Unsupported motor packet")
    with torch.random.fork_rng(devices=[]):
        config = Config(**data["config"])
        model = PredictiveSystem(
            FiberJEPA(config),
            Motor(latent=config.latent),
            {k: Calibration(v) for k, v in data["normalization"].items()},
        )
    if sum(p.numel() for p in model.parameters()) != data["parameters"]:
        raise ValueError("Changed parameter count")
    model.load_state_dict(data["weights"], strict=True)
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError("Nonfinite model")
    return model.eval().to(device)
