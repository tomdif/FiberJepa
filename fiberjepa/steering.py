"""Editable timing for simulated TwoRoom routes. This module never drives hardware."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from fiber.multimodal import Signal
from fiber.multimodal.signals import parse

PACES = ("slow", "normal", "fast")
DURATIONS = (20, 16, 12)
DIRECTIONS = ("right", "left", "down", "up")
_AXES = ((1, 0), (-1, 0), (0, 1), (0, -1))
CHECKPOINT = "bbc8b5d0767c3c0a2332c1e308867d9d2943f4d4969cb29eb511178357ff46be"


@dataclass(frozen=True, slots=True)
class Edit:
    """The only two fields allowed to affect the timing of an existing plan."""

    pace: str
    steady: bool

    def __post_init__(self):
        if type(self.pace) is not str or self.pace not in (*PACES, "decline"):
            raise ValueError("Unknown pace")
        if type(self.steady) is not bool or (self.pace == "decline" and self.steady):
            raise ValueError("Invalid steadiness flag")

    def to_dict(self):
        return {"pace": self.pace, "steady": self.steady}

    @classmethod
    def from_dict(cls, value):
        if type(value) is not dict or set(value) != {"pace", "steady"}:
            raise ValueError("An edit needs exactly pace and steady")
        return cls(value["pace"], value["steady"])

    @property
    def code(self) -> int:
        return 6 if self.pace == "decline" else 2 * PACES.index(self.pace) + int(self.steady)

    @classmethod
    def decode(cls, code: int):
        if type(code) is not int or not 0 <= code <= 6:
            raise ValueError("Expected an edit code from 0 through 6")
        return cls("decline", False) if code == 6 else cls(PACES[code // 2], bool(code % 2))


def _basis(route):
    if type(route) is not int or not 0 <= route < 8:
        raise ValueError("Unknown route")
    axis = np.array(_AXES[route // 2], dtype=np.float64)
    return axis, np.abs(axis[::-1]) * (2 * (route % 2) - 1)


def _pulse(n, total, steady):
    # Discrete minimum of sum (v[t+1]-v[t])^2 with fixed sum, surrounded
    # by two zero commands. Its Euler equation has constant second difference.
    v = np.ones(n, dtype=np.float64)
    if steady:
        j = np.arange(1, n + 1, dtype=np.float64)
        v = j * (n + 1 - j)
    return v * (total / v.sum())


def timed_commands(route: int, edit: Edit) -> np.ndarray:
    """Return a bounded, two-axis program, or zero rows for a declined request."""
    forward, side = _basis(route)
    if type(edit) is not Edit:
        raise ValueError("Expected a discrete timing edit")
    if edit.pace == "decline":
        return np.empty((0, 2), np.float32)
    n = DURATIONS[PACES.index(edit.pace)]
    v = _pulse(n, 8.0, edit.steady)
    bump = _pulse(n // 4, 2.0, edit.steady)
    w = np.concatenate((bump, np.zeros(n // 2), -bump))
    commands = np.outer(v, forward) + np.outer(w, side)
    if np.max(np.abs(commands)) > 1 or not np.allclose(
        commands.sum(0), 8 * forward, rtol=0, atol=1e-10
    ):
        raise ArithmeticError("Timing changed the command integral or limits")
    return commands.astype(np.float32)


def routes() -> np.ndarray:
    """Reference proposals before retiming. Each entry is one open-loop curve."""
    bank = []
    for i in range(8):
        forward, side = _basis(i)
        bank.append(forward + np.outer([1, 1, 0, 0, 0, 0, -1, -1], side))
    return np.asarray(bank, np.float32)


@torch.inference_mode()
def route_scores(p, images, positions, directions, *, permutations=None):
    """Score only the fixed goal and original eight routes. No modifier is an input."""
    if (
        not isinstance(directions, (list, tuple))
        or not directions
        or any(type(s) is not str or s not in DIRECTIONS for s in directions)
    ):
        raise ValueError("Expected one compass direction per room")
    b = len(directions)
    xy = torch.as_tensor(positions, device=p.device, dtype=torch.float32)
    if xy.shape != (b, 2) or not torch.isfinite(xy).all():
        raise ValueError("Expected one finite planar position per room")
    current = p.calibration["tworoom"].normalize("state", xy)
    pic = p.image(torch.as_tensor(images, device=p.device))
    if len(pic.values) != b:
        raise ValueError("Expected one camera view per room")
    initial = p.model.observe({"rgb": pic, "state": Signal.now(current)})
    goal = p.embed({"text": p.text(directions)})
    prediction = p.model.predict(initial, [("state", 8)], cue=goal)
    intent = prediction.values[:, 0, :2] - current
    idx = torch.arange(8, device=p.device).expand(b, 8)
    if permutations is not None:
        order = torch.as_tensor(permutations, device=p.device)
        if (
            order.shape != (b, 8)
            or order.dtype not in (torch.int32, torch.int64)
            or not torch.equal(order.sort(1).values, idx)
        ):
            raise ValueError("Expected permutations of all eight routes")
        idx = order
    plans = torch.as_tensor(routes(), device=p.device)[idx]
    outcomes = p.model.candidates(initial, [("state", 8)], plans).values[:, :, 0, :2]
    scores = ((outcomes - current[:, None]) * intent[:, None]).sum(-1)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite predicted displacement")
    return scores


@torch.inference_mode()
def concepts_input(p, history):
    """Features for the supervised readout. Each row uses exactly one sensor."""
    if set(history) not in ({"audio"}, {"text"}):
        raise ValueError("Supply a recording or a written modifier")
    memory = p.model.observe(history)
    return torch.cat([memory.slots.mean(1), p.model.encoder.embed(memory)], dim=1)


@torch.inference_mode()
def modifier_tokens(p, history):
    # Retain local evidence that can disappear when averaging memory.
    if set(history) not in ({"audio"}, {"text"}):
        raise ValueError("Supply one spoken or written request")
    name, signal = next(iter(history.items()))
    samples = parse(name, signal)
    features, valid = p.model.encoder.sensors.content(name, samples)
    tokens = features.flatten(1, 2)
    return tokens.masked_fill(~valid.flatten(1, 2).unsqueeze(-1), 0)


def movement(positions: np.ndarray) -> dict[str, np.ndarray]:
    """Positions include the start. Speed and acceleration use a unit simulator tick."""
    xy = np.asarray(positions, dtype=np.float64)
    if xy.ndim < 2 or xy.shape[-1] != 2 or xy.shape[-2] < 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite planar trajectories including their origins")
    v = np.diff(xy, axis=-2)
    zero = np.zeros_like(v[..., :1, :])
    a = np.diff(v, prepend=zero, append=zero, axis=-2)
    speed = np.linalg.norm(v, axis=-1)
    return dict(
        length=speed.sum(-1),
        speed=speed.mean(-1),
        peak=speed.max(-1),
        acceleration=np.sqrt((a**2).sum(-1).mean(-1)),
    )
