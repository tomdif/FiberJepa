"""Adapt forecasts using a summary of past visual motion, once per real step."""

from __future__ import annotations

import torch

from experiments.tempo.swivel import Swivel
from fiber.pro.policy import Packed
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.recovery import Extend

from .data import OUT
from .fit import restore
from .model import MEMORY, MODES, advance, innovation, normalize, proposal


class Effects(Swivel):
    """Fixed evidence for all candidates and for all steps of each forecast."""

    def __init__(self, base, net, batch, count, strength=1.0, limit=14):
        super().__init__(base, net, strength=strength)
        self.limit = limit
        self.register_buffer("context", base.kernel.new_zeros(batch * count, MEMORY))

    def rollout(self, x, actions):
        path = []
        for t, u in enumerate(actions.unbind(-2)):
            if t < self.limit:
                x, _, _ = advance(self.correction, self.base, x, u, self.context, self.strength)
            else:
                x, _ = self.base.step(x, u)
            path.append(x)
        return torch.stack(path, -2)


class Remember:
    """Read the transition ending *now*. No information from unexecuted actions."""

    def __init__(self, policy, effects, packed, remember):
        self.policy = policy
        self.effects = effects
        self.packed = packed
        self.remember = remember
        self.previous = None
        self.total = effects.context.new_zeros(policy.n, MEMORY + 1)

    def solve(self, x, *args):
        if self.policy.tick == 0:
            self.total.zero_()
            self.previous = None
        if self.remember and self.previous is not None:
            # x includes the actual previous command, including any braking override.
            action = x[:, 6:8]
            f, frame, _, y, _ = proposal(self.effects.base, self.previous, action)
            delta, weight = innovation(self.previous, y, x, frame)
            message, _ = self.effects.correction.memory(f, delta, weight)
            self.total.add_(message)
        self.previous = torch.cat([x, self.policy.geometry[:, 2:10]], -1)
        self.effects.context.view(len(x), -1, MEMORY).copy_(normalize(self.total)[:, None, :])
        return self.packed.solve(x, *args)


@torch.no_grad()
def make(
    mode,
    fit=0,
    *,
    batch=40,
    device="cuda",
    graph=True,
    rectify=False,
    folder=OUT,
    strength=1.0,
    limit=14,
    forget=False,
    seed=0,
):
    """Wrap the same controller. Offline training labels have no serving interface."""
    p = TempoPolicy(batch, device, seed=fit, rectify=rectify, graph=False)
    if mode == "tempo":
        p.solver = Packed(p.search, batch, graph)
    else:
        with torch.random.fork_rng(devices=[]):
            net = restore(folder / f"{mode}_{seed}.pt", device, mode)
        effects = Effects(p.model, net, batch, p.search.n, strength, limit)
        p.search.m = effects
        p.solver = Remember(
            p, effects, Packed(p.search, batch, graph), MODES[mode][0] and not forget
        )
    return Extend(p, prefix=25, final=25)
