"""Estimate changes in the effect of commands using only successive RGB observations.

Within an episode, fit a regularized two-dimensional linear correction to
the model's own predicted motion. Apply its inverse only along the actuator
directions the image model can see. No task index or simulator is required.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import NamedTuple

import torch

from .shared.interface import history, images
from .shared.lens import inverse
from .shared.roles import tapped


@dataclass(frozen=True)
class Settings:
    ridge: float = 0.01
    decay: float = 0.9
    threshold: float = 0.04
    strength: float = 1.0
    history: bool = True
    diagonal: bool = False

    def __post_init__(self):
        if not (
            self.ridge > 0
            and 0 < self.decay <= 1
            and 0 <= self.threshold < 0.5
            and 0 < self.strength <= 1
        ):
            raise ValueError("Invalid response regularizer or rate")


TRIALS = {
    "original": None,
    "joint": Settings(),
    "axes": Settings(diagonal=True),
    "fast": Settings(0.0025, 0.65),
    "steady": Settings(0.02, 1),
    "delayed": Settings(threshold=0.10),
    "outgoing": Settings(history=False),
    "partial": Settings(strength=0.65),
}


class State(NamedTuple):
    inner: object
    marker: torch.Tensor
    kernel: torch.Tensor
    confidence: torch.Tensor
    history: torch.Tensor
    sent: torch.Tensor
    gram: torch.Tensor
    cross: torch.Tensor


def invert(matrix):
    """Invert a batch of nonsingular 2 by 2 matrices without host synchronization."""
    a, b = matrix.unbind(-2)
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return (
        torch.stack((b[:, 1], -a[:, 1], -b[:, 0], a[:, 0]), 1).reshape(-1, 2, 2)
        / det[:, None, None]
    )


def learn(gram, cross, x, y, trust, spec):
    """Discounted least squares of observed minus predicted motion in the image."""
    size = x.norm(dim=1)
    delta = y - x
    # Screen out a lost marker and reduce leverage of unusually long trips.
    credible = delta.norm(dim=1) < 0.85 * size + 0.035
    reliability = ((trust - 0.4) / 0.5).clamp(0, 1)
    w = reliability * credible * (size > 0.03) * (0.45 / size.clamp_min(0.45)).square()
    xt = (x * w[:, None])[:, :, None]
    gram = spec.decay * gram + xt * x[:, None]
    cross = spec.decay * cross + xt * delta[:, None]
    eye = torch.eye(2, device=x.device, dtype=x.dtype)[None]
    normal = gram + spec.ridge * eye
    if spec.diagonal:
        change = (
            eye * cross.diagonal(dim1=1, dim2=2)[:, None] / normal.diagonal(dim1=1, dim2=2)[:, None]
        )
    else:
        change = invert(normal) @ cross
    magnitude = change.flatten(1).norm(dim=1)
    # Frobenius norm below one keeps I + change invertible.
    control = (0.55 / magnitude.clamp_min(0.55)) * reliability * spec.strength
    if spec.threshold:
        control = control * ((magnitude - spec.threshold) / spec.threshold).clamp(0, 1)
    return gram, cross, change * control[:, None, None]


def transport(commands, mapping, change):
    """Change only observable directions. Preserve the actuator null space before bounding."""
    return (commands + ((commands @ mapping) @ change) @ inverse(mapping)).clamp(-1, 1)


class Calibrated:
    """Wrap an eager Unified controller without changing its fitting or search."""

    def __init__(self, policy, settings):
        self.policy = policy
        self.step = policy.step
        self.lens = getattr(policy, "actor", policy).lens
        self.device = policy.device
        self.spec = settings
        self.meta = dict(policy.meta, response=asdict(settings))
        if self.step not in (5, 10):
            raise ValueError("Expected five or ten commands")

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        n, _, width = obs.history.shape
        if n != len(memory) or not n or any((t is not None) != bool(obs.replan) for t in memory):
            raise ValueError("Mixed stream starts or missing history")
        current, goal = [
            torch.as_tensor(images(x), device=self.device) for x in (obs.current, obs.goal)
        ]
        view = self.lens.read(current, goal)
        marker = view.state[:, :2]
        recent = torch.as_tensor(history(obs.history), device=self.device)
        mapping = view.kernel.reshape(n, 3, 5, 2).sum(1)[:, :width]
        feed = obs
        if obs.replan:

            def prev(key):
                return torch.stack([getattr(entry, key) for entry in memory])

            request = torch.cat((prev("sent")[:, :-5], recent), 1)
            expected = (tapped(prev("history"), request) @ prev("kernel")).sum(1)
            measured = marker - prev("marker")
            trust = torch.minimum(view.active, prev("confidence"))
            g, c, e = learn(prev("gram"), prev("cross"), expected, measured, trust, self.spec)
            if self.spec.history:
                effective = transport(recent[:, :, :width], mapping, e)
                feed = SimpleNamespace(
                    current=obs.current, goal=obs.goal, history=effective.cpu().numpy(), replan=True
                )
            inner = [v.inner for v in memory]
        else:
            inner = memory
            g = marker.new_zeros((n, 2, 2))
            c = e = g
        plan, updated = self.policy.recurrent(feed, inner)
        commands = torch.as_tensor(plan[:, : self.step], device=self.device)
        if obs.replan:
            eye = torch.eye(2, device=commands.device, dtype=commands.dtype)[None]
            commands = transport(commands, mapping, invert(eye + e) - eye)
        out = commands.contiguous().cpu().numpy()
        padded = commands.new_zeros((n, self.step, 5))
        padded[:, :, :width] = commands
        state = [
            State(
                updated[j],
                *(v[j].clone() for v in (marker, view.kernel, view.active, recent, padded, g, c)),
            )
            for j in range(n)
        ]
        return out, state


def wrap(actor, method):
    setting = TRIALS[method]
    if setting is None:
        return actor
    return Calibrated(actor, setting)
