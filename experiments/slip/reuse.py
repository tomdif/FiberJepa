"""Carry a visual contact summary across a reset, with a check on new evidence."""

from __future__ import annotations

import torch

from experiments.transfer.records import require
from fiber.pro.model import initial, next_state

from .controller import Remember
from .model import MEMORY, corrected, innovation, normalize, proposal
from .probe import residual
from .surface import policy

STEPS = 12


def encode(base, net, visible, commands, geometry):
    """Input is a completed prefix of another task. No grade or coefficient."""
    require(
        visible.shape[1:] == (STEPS + 1, 6) and commands.shape[1:] == (STEPS, 2),
        "Expected an observed calibration prefix",
    )
    state = initial(visible[:, 0])
    boxes = geometry[:, 2:10]
    memory = visible.new_zeros(len(state), MEMORY + 1)
    for t, u in enumerate(commands.unbind(1)):
        previous = torch.cat([state, boxes], -1)
        state = next_state(state, visible[:, t + 1], u)
        f, frame, _, y, _ = proposal(base, previous, u)
        delta, weight = innovation(previous, y, state, frame)
        msg, _ = net.memory(f, delta, weight)
        memory.add_(msg)
    return memory


def trust_change(old_error, new_error):
    """A bounded update, positive if the earlier history predicted this move better."""
    return 4.0 * (new_error - old_error) / (1.0 + old_error + new_error)


class Carry(Remember):
    """One donor per reset. The only persistent statistic is its visual summary."""

    def __init__(self, parent):
        super().__init__(parent.policy, parent.effects, parent.packed, True)
        self.donor = torch.zeros_like(self.total)
        self.score = torch.zeros_like(self.total[:, :1])
        self.style = "reset"
        self.log = []

    def bind(self, style, history):
        require(style in ("reset", "carry", "guard", "fade"), "Memory policy")
        require(history.shape == self.total.shape and torch.isfinite(history).all(), "History")
        self.donor.copy_(history)
        self.style = style

    def blend(self):
        if self.style == "reset":
            weight = torch.zeros_like(self.score)
        elif self.style == "carry":
            weight = torch.ones_like(self.score)
        else:
            # Prior precision at most three observations. Discount old evidence
            # as motion from the new episode accumulates.
            limit = 3.0 / self.donor[:, -1:].clamp_min(3.0)
            if self.style == "fade":
                weight = limit * torch.exp(-0.90 * self.total[:, -1:])
            else:
                weight = limit * torch.exp(-0.16 * self.total[:, -1:]) * self.score.sigmoid()
        return normalize(self.total + self.donor * weight), weight

    def solve(self, x, *args):
        if self.policy.tick == 0:
            self.total.zero_()
            self.score.fill_(2.0)
            self.log = []
            self.previous = None
        if self.previous is not None:
            action = x[:, 6:8]
            info = proposal(self.effects.base, self.previous, action)
            f, frame, _, y, _ = info
            delta, w = innovation(self.previous, y, x, frame)
            net = self.effects.correction
            if self.style == "guard":
                # Both predictions use the actual command and information
                # available before seeing x. Never test a hypothetical action.
                old = corrected(net, info, normalize(self.donor + self.total))[0]
                new = corrected(net, info, normalize(self.total))[0]
                e_old = residual(old, x)[:, :1]
                e_new = residual(new, x)[:, :1]
                self.score.add_(trust_change(e_old, e_new)).clamp_(-7.0, 3.0)
            msg, _ = net.memory(f, delta, w)
            self.total.add_(msg)
        self.previous = torch.cat([x, self.policy.geometry[:, 2:10]], -1)
        h, weight = self.blend()
        self.log.append(torch.cat([weight, self.score, self.total[:, -1:]], -1))
        self.effects.context.view(len(x), -1, MEMORY).copy_(h[:, None, :])
        return self.packed.solve(x, *args)


def build(name, seed):
    model = policy(name, seed)
    parent = model.policy
    parent.solver = Carry(parent.solver)
    return model


def calibration(model, logged):
    solver = model.solver

    def on_device(key):
        return torch.as_tensor(logged[key], device=solver.total.device, dtype=solver.total.dtype)

    return encode(
        solver.effects.base,
        solver.effects.correction,
        on_device("observation")[:, : STEPS + 1],
        on_device("actions")[:, :STEPS],
        on_device("geometry"),
    )
