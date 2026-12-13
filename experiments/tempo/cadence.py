"""Explore clock scoring, using exactly the same two proposal rounds."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed
from fiber.pro.search import error
from fiber.tempo.features import encode
from fiber.tempo.model import load
from fiber.tempo.search import TempoSearch


class Cadence(TempoSearch):
    def __init__(self, model, seed, options):
        self.options = options
        directory = "models/school"
        super().__init__(
            model,
            load(f"{directory}/tempo_inverse_{seed}.pt", model.kernel.device),
            load(f"{directory}/tempo_time_{seed}.pt", model.kernel.device),
        )
        if "dense" in options:
            self.steps = torch.arange(13, device=self.device)
            self.ws = torch.linspace(1.0, 0.34, 13, device=self.device)
            self.ws = self.ws / self.ws.sum()
        if "soon" in options:
            self.steps = torch.tensor([0, 1, 2, 4, 7], device=self.device)
        if "wide" in options:
            self.jitter = 0.55
        if "narrow" in options:
            self.jitter = 0.21

    def remaining(self, y, g):
        b = len(y)
        goal = g[:, None, None]
        z = encode(y[:, :, self.steps, :], goal, self.boxes(b)[:, None, None])
        logits = self.critic(z)
        prob = logits.sigmoid()
        dist, turn = error(y, goal)
        arrived = ((dist <= 8.25) & (turn < 0.33)).float().cumsum(-1)[:, :, self.steps] > 0
        mid = self.steps + 1
        left = self.left - mid
        visible = (left > 0).float() * self.ws
        k = left.clamp(1, 16).long() - 1
        index = k[None, None, :, None].expand(*logits.shape[:-1], 1)
        conf = logits.gather(-1, index).squeeze(-1)
        misses = 1.0 - prob.gather(-1, index).squeeze(-1)
        steps = (1.0 - prob).sum(-1) + 4.0 * (1.0 - prob[..., -1])
        if "floor" in self.options:
            steps = (1.0 - prob).pow(2.2).sum(-1) + 2.0 * (1.0 - prob[..., -1])
        score = steps + 5.5 * misses
        if "log" in self.options:
            # Keep a gradient between low-probability routes.
            score = steps + 1.5 * misses + 2.1 * F.softplus(-0.72 * conf)
        if "odds" in self.options:
            score = steps + 2.25 * (4.0 - conf.clamp(-6.0, 4.0))
        if "confident" in self.options:
            score = steps * 0.69 + 11.0 * misses
        if "speed" in self.options:
            score = 2.0 * steps + 8.0 * misses
        if "mild" in self.options:
            score = 0.51 * score
        score = torch.where(arrived, 0.0, score)
        if "minimum" in self.options:
            # With replanning the best intermediate continuation can matter
            # more than the performance of following a path all the way.
            s = (score + mid).masked_fill(visible <= 0, 1000.0).amin(-1).clamp_max(80.0)
            return 0.7 * s + 0.3 * (score * visible).sum(-1) / visible.sum().clamp_min(0.25)
        return (score * visible).sum(-1) / visible.sum().clamp_min(0.25)

    def cost(self, x, g, a, scale):
        raw = super().cost(x, g, a, scale)
        if "dock" in self.options:
            y = self.predicted.view(len(x), self.n, self.h, -1)
            dist, turn = error(y, g[:, None, None])
            bound = torch.maximum(dist / 8.54, turn / 0.339)
            available = self.times <= self.left.clamp_min(1.0)
            residual = bound.masked_fill(~available, 1.0e3).amin(-1)
            dock = (1.33 - residual).clamp(0.0, 0.53)
            raw = raw - (32.0 if "light" in self.options else 83.0) * dock
        return raw


@torch.no_grad()
def cadence(name, options, seed, method):
    from experiments.replication.design import COUNT

    if method != "fiber":
        raise ValueError(method)
    policy = ContourPolicy(COUNT, "cuda", f"models/{name}_{seed}.pt", rectify=False, graph=False)
    policy.search = Cadence(policy.model, seed, options)
    policy.solver = Packed(policy.search, COUNT, True)
    return policy
