"""Two-stage receding-horizon search with a fixed number of predictions."""

from __future__ import annotations

import math

import torch

from fiber.contour.search import DeadlineSearch
from fiber.pro.search import ArcSearch, pick

from .routes import via
from .scoring import Scoring


def straighten(actions):
    """Preserve the command sum and final two commands of each proposal."""
    prefix = actions[..., :-2, :]
    flat = prefix.mean(-2, keepdim=True).expand_as(prefix)
    return torch.cat([flat, actions[..., -2:, :]], -2)


class TempoSearch(Scoring, DeadlineSearch):
    """Search 192 candidates twice, keeping eight at each round.

    A geometric route and a proposal drawn from the flow each cost one
    forecast. Branching splices a new continuation onto an earlier prefix
    and replaces a perturbed candidate. No partial rollout is free.
    """

    def __init__(
        self,
        model,
        flow,
        critic,
        *,
        method="fiber",
        waypoints=True,
        branch=True,
        learned_branch=True,
    ):
        super().__init__(model, method)
        self.critic = critic
        self.flow = flow
        self.waypoints = waypoints
        self.branch = branch
        self.learned_branch = learned_branch and flow is not None
        self.steps = torch.tensor([1, 3, 6, 9, 12], device=self.device)
        self.ws = torch.tensor([0.21, 0.25, 0.23, 0.20, 0.11], device=self.device)

    def boxes(self, b):
        return torch.cat(
            [v.view(b, self.n, 2, 2)[:, 0] for v in (self.m.offset, self.m.radius)], -1
        ).flatten(1)

    def noise(self, sign):
        # Invert the CDF used for the geometric proposals, and reverse
        # signs for the continuations. This does not add any random draws.
        z = torch.erfinv((2.0 * self.samples - 1.0).clamp(-0.999999, 0.999999))
        return (z * (sign * 1.41421356)).reshape(len(z), 72, 28)

    def approach(self, x, g, count):
        if count != 144:
            raise ValueError("This sampler requires 144 fresh proposals")
        arcs = ArcSearch.approach(self, x, g, count)
        b = len(x)
        r = torch.randn(b, count, 2, 7, device=x.device)
        self.samples = 0.5 * (1.0 + torch.erf(r.flatten(-2) / math.sqrt(2.0)))
        if self.method == "smooth":
            return (
                (0.40 * r[..., :1] + 0.42 * r[..., 1:] @ self.basis)
                .transpose(-1, -2)
                .clamp(-1.0, 1.0)
            )
        if self.waypoints:
            proposals = via(self, x[:, None], g, self.samples)
            arcs = torch.cat([arcs[:, :72], proposals[:, 72:]], 1)
        if self.flow is not None:
            plan = self.flow.sample(x, g, self.boxes(b), self.noise(1), n=7)
            arcs = torch.cat([(1.23 * plan).clamp(-1, 1), arcs[:, 72:]], 1)
        return straighten(arcs) if self.method == "chord" else arcs

    def split(self, x, g, keep, states, new):
        """Propose continuations around the first predicted motion."""
        b, n, h = states.shape[:3]
        amount = 96
        repeat = amount // n
        r = self.samples[:, :amount]
        moved = (states[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1) > 1.0
        start = torch.where(moved.any(-1), moved.int().argmax(-1) + 1, 1).repeat(1, repeat)
        width = (self.left.clamp(1.0, h) - start).clamp_min(1.0)
        hit = (start + (r[..., 12] - 0.24) * width).long().clamp(1, h - 1)
        state = (
            states.repeat(1, repeat, 1, 1)
            .gather(2, (hit - 1)[..., None, None].expand(-1, -1, 1, 15))
            .squeeze(2)
        )
        future = via(self, state, g, r)
        if self.learned_branch:
            j = 72
            actions = self.flow.sample(
                state[:, :j].reshape(b * j, -1),
                g[:, None].expand(-1, j, -1).reshape(b * j, -1),
                self.boxes(b)[:, None].expand(-1, j, -1).reshape(b * j, -1),
                self.noise(-1).reshape(b * j, 1, 28),
                n=5,
            ).reshape(b, j, h, 2)
            future = torch.cat([(actions * 1.23).clamp(-1.0, 1.0), future[:, j:]], 1)
        t = torch.arange(h, device=x.device) - hit[..., None]
        suffix = future.gather(2, t.clamp_min(0)[..., None].expand(-1, -1, -1, 2))
        child = torch.where(t[..., None] < 0, keep.repeat(1, repeat, 1, 1), suffix)
        if self.method == "chord":
            child = straighten(child)
        return torch.cat([new[:, :-amount], child], 1)

    def __call__(self, x, g, warm, scale):
        fresh = self.approach(x, g, 3 * self.n // 4)
        saved = self.perturb(warm, self.n // 4, self.jitter * 1.4)
        a = torch.cat([fresh, saved], 1)
        first = self.cost(x, g, a, scale)
        rank = first.topk(self.keep, 1, largest=False).indices
        keep = pick(a, rank)
        second = self.perturb(keep, self.n, self.jitter)
        if self.branch and self.method != "smooth":
            states = pick(self.predicted.view(len(x), self.n, self.h, -1), rank)
            second = self.split(x, g, keep, states, second)
        best = self.cost(x, g, second, scale).topk(self.keep, 1, largest=False)
        return pick(second, best.indices), best.values[:, 0]
