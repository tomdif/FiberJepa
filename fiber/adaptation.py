"""Adapt the image-plane response estimate using only observed motions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch

from . import response
from .response import Calibrated, State, invert, transport
from .shared.interface import history, images
from .shared.roles import tapped


@dataclass(frozen=True)
class Update:
    ridge: float = 0.01
    discount: bool = False
    rotation: bool = False

    def __post_init__(self):
        if not 0 < self.ridge <= 1:
            raise ValueError("Positive regularization required")

    def settings(self):
        return replace(response.TRIALS["outgoing"], ridge=self.ridge)


TRIALS = {
    "ordinary": Update(),
    "sensitive": Update(0.0025),
    "discount": Update(discount=True),
    "recent": Update(0.0025, True),
    "perpendicular": Update(0.0025, False, True),
    "both": Update(0.0025, True, True),
}


def turn(matrix):
    """Conjugate by a right-angle rotation acting on row vectors."""
    a, b = matrix.unbind(1)
    return torch.stack((b[:, 1], -b[:, 0], -a[:, 1], a[:, 0]), 1).reshape_as(matrix)


def retain(gram, cross, x, y, trust, spec):
    """Retain previous observations when uncertain or when a change is unlikely."""
    eye = torch.eye(2, device=x.device, dtype=x.dtype)[None]
    coefficient = x[:, None] @ invert(gram + spec.ridge * eye)
    square = x.square().sum(1)
    support = ((coefficient @ gram).squeeze(1) * x).sum(1) / square.clamp_min(1e-8)
    error = (y - x - (coefficient @ cross).squeeze(1)).norm(dim=1)
    size = square.sqrt()
    surprise = (error / (0.015 + 0.1 * size) - 1).clamp(0, 1)
    valid = ((y - x).norm(dim=1) < 0.85 * size + 0.035) & (size > 0.03)
    confidence = ((trust - 0.4) / 0.5).clamp(0, 1)
    w = support.clamp(0, 1) * surprise * valid * confidence
    return (1 - 0.95 * w)[:, None, None]


def estimate(gram, cross, trust, spec):
    """Complete a weakly observed direction only for the current prediction."""
    eye = torch.eye(2, dtype=gram.dtype, device=gram.device)[None]
    trace = gram.diagonal(dim1=1, dim2=2).sum(1)
    weight = (spec.ridge / (spec.ridge + trace))[:, None, None]
    normal = gram + weight * turn(gram) + spec.ridge * eye
    effect = invert(normal) @ (cross + weight * turn(cross))
    magnitude = effect.flatten(1).norm(dim=1)
    reliability = ((trust - 0.4) / 0.5).clamp(0, 1)
    cap = 0.55 / magnitude.clamp_min(0.55) * reliability * spec.strength
    if spec.threshold:
        cap = cap * ((magnitude - spec.threshold) / spec.threshold).clamp(0, 1)
    return effect * cap[:, None, None]


def adapt(gram, cross, x, y, trust, rule):
    spec = rule.settings()
    if rule.discount:
        factor = retain(gram, cross, x, y, trust, spec)
        gram, cross = gram * factor, cross * factor
    gram, cross, effect = response.learn(gram, cross, x, y, trust, spec)
    if rule.rotation:
        effect = estimate(gram, cross, trust, spec)
    return gram, cross, effect


class Adaptive(Calibrated):
    """Use the original observation and command interface at both intervals."""

    def __init__(self, policy, rule):
        super().__init__(policy, rule.settings())
        self.adaptation = rule
        self.meta["adaptation"] = asdict(rule)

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
        if obs.replan:

            def prev(key):
                return torch.stack([getattr(entry, key) for entry in memory])

            request = torch.cat((prev("sent")[:, :-5], recent), 1)
            expected = (tapped(prev("history"), request) @ prev("kernel")).sum(1)
            measured = marker - prev("marker")
            trust = torch.minimum(view.active, prev("confidence"))
            g, c, e = adapt(prev("gram"), prev("cross"), expected, measured, trust, self.adaptation)
            inner = [v.inner for v in memory]
        else:
            inner = memory
            g = marker.new_zeros((n, 2, 2))
            c = e = g
        plan, updated = self.policy.recurrent(obs, inner)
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
    if isinstance(actor, Calibrated):
        raise ValueError("Use an uncorrected controller")
    if method == "ordinary":
        return response.wrap(actor, "outgoing")
    return Adaptive(actor, TRIALS[method])
