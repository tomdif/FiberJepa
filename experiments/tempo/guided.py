"""Rank predicted intermediate states by estimated time to finish."""

from __future__ import annotations

import torch

from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed
from fiber.pro.search import error
from fiber.tempo.features import encode
from fiber.tempo.model import load

from .planner import Planner


class Guided(Planner):
    def __init__(self, model, options, method, seed):
        super().__init__(model, options, method)
        self.critic = None
        self.flow = None
        self.steps = torch.tensor([1, 3, 6, 9, 12], device=self.device)
        self.ws = torch.tensor([0.21, 0.25, 0.23, 0.20, 0.11], device=self.device)
        if "value" in options:
            folder = "models"
            if "early" in options:
                folder = "models/early"
            self.critic = load(f"{folder}/tempo_time_{seed}.pt", self.device)
        if "flow" in options:
            self.flow = load(f"models/tempo_inverse_{seed}.pt", self.device)
        if "short" in options:
            self.steps = torch.tensor([0, 1, 2, 3, 5], device=self.device)
        if "late" in options:
            self.steps = torch.tensor([3, 6, 8, 10, 13], device=self.device)

    def boxes(self, b):
        return torch.cat(
            [v.view(b, self.n, 2, 2)[:, 0] for v in (self.m.offset, self.m.radius)], -1
        ).flatten(1)

    def approach(self, x, g, count):
        old = super().approach(x, g, count)
        if self.flow is None:
            return old
        # The normal draw has 2,016 scalars per task. Reuse it as 72
        # independent points in a 28-dimensional action space.
        k = 72 if "lots" in self.options else 32 if "few" in self.options else 48
        noise = torch.erfinv((2.0 * self.samples - 1.0).clamp(-0.999999, 0.999999)) * 1.41421356
        noise = noise.reshape(len(x), 72, 28)[:, :k]
        planned = self.flow.sample(x, g, self.boxes(len(x)), noise, n=7)
        if "boost" in self.options:
            planned = (planned * 1.23).clamp(-1.0, 1.0)
        return torch.cat((planned, old[:, k:]), 1)

    def remaining(self, y, g):
        b = len(y)
        future = y[:, :, self.steps, :]
        goal = g[:, None, None]
        z = encode(future, goal, self.boxes(b)[:, None, None])
        prob = self.critic(z).sigmoid()
        dist, turn = error(y, goal)
        # Later commands are not charged for exiting after an early predicted
        # stop. The deployed controller will brake as soon as it sees entry.
        arrived = ((dist <= 8.25) & (turn < 0.33)).float().cumsum(-1)[:, :, self.steps] > 0
        mid = self.steps + 1
        left = self.left - mid
        visible = (left > 0).float() * self.ws
        k = left.clamp(1, 16).long() - 1
        chance = prob.gather(-1, k[None, None, :, None].expand(*prob.shape[:-1], 1)).squeeze(-1)
        misses = 1.0 - chance
        more = 1.0 - prob[..., -1]
        steps = (1.0 - prob).sum(-1) + 4.0 * more
        score = steps + 5.5 * misses
        if "chance" in self.options:
            score = 1.5 * steps + 14.0 * misses
        # The clock already includes all time to the selected intermediate
        # state. Arrival earlier than that is always preferable.
        score = torch.where(arrived, 0.0, score)
        return (score * visible).sum(-1) / visible.sum().clamp_min(0.25)

    def cost(self, x, g, a, scale):
        raw = super().cost(x, g, a, scale)
        if self.critic is None:
            return raw
        states = self.predicted.view(len(x), self.n, self.h, -1)
        weight = 1.75 if "light" in self.options else 6.4 if "heavy" in self.options else 3.35
        if "strong" in self.options:
            weight = 11.5
        if "max" in self.options:
            weight = 19.5
        return raw + weight * self.remaining(states, g)


@torch.no_grad()
def policy_for(name, options, seed, method):
    from experiments.replication.design import COUNT

    policy = ContourPolicy(
        COUNT, "cuda", f"models/{name}_{seed}.pt", method=method, rectify=False, graph=False
    )
    policy.search = Guided(policy.model, options, method, seed)
    policy.solver = Packed(policy.search, COUNT, True)
    return policy
