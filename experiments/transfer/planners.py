"""The policy interface accepts two RGB views. No camera or shape enters the planner."""

from __future__ import annotations

import torch

from experiments.pro_policy import Smooth, Static
from fiber.pro.model import initial, next_state, point_command
from fiber.pro.policy import Packed, Policy
from fiber.pro.search import ArcSearch, error

from .design import BUDGET, CHUNK, METHODS, PROPOSAL_RNG


def flatten_prefix(actions):
    """Fix the final two vectors and the sum of the preceding vectors."""
    first = actions[..., :-2, :]
    avg = first.mean(-2, keepdim=True).expand_as(first)
    return torch.cat([avg, actions[..., -2:, :]], dim=-2)


class Proposals(Static):
    """Each arm consumes the same uniform and Gaussian draws, in that order.

    The two dummy draws keep the perturbation and exploration streams aligned.
    Only the requested 144 initial candidates are ever passed to the cost.
    """

    def __init__(self, model, method):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        super().__init__(model, **BUDGET)

    def commands(self, x, points):
        if self.method == "static":
            return Static.commands(self, x, points)
        return ArcSearch.commands(self, x, points)

    def approach(self, x, g, count):
        if self.method == "smooth":
            torch.rand(len(x), count, 14, device=self.device)
            return Smooth.approach(self, x, g, count)
        actions = ArcSearch.approach(self, x, g, count)
        torch.randn(len(x), count, 2, 7, device=self.device)
        if self.method == "chord":
            return flatten_prefix(actions)
        return actions


class Controller(Policy):
    """Match the frozen controller and keep the score count constant even at rest."""

    @torch.no_grad()
    def __init__(self, n, device, checkpoint, method, graph=True):
        super().__init__(
            n,
            torch.device(device),
            path=checkpoint,
            graph=0,
            trim=42,
            rng=PROPOSAL_RNG,
            n=BUDGET["n"],
            h=BUDGET["h"],
            iters=BUDGET["iters"],
            chunk=CHUNK,
        )
        self.search = Proposals(self.model, method)
        self.solver = Packed(self.search, min(CHUNK, n), graph)

    @torch.no_grad()
    def act(self, images):
        z = self.sensor(images.to(self.device))
        x = initial(z) if self.xyz is None else next_state(self.xyz, z, self.u)
        self.xyz = x
        distance, yaw = error(z, self.goal)
        resting = (distance <= 8.25) & (yaw < 0.33)
        q = (distance.square() + (yaw * 30.0).square()).sqrt()
        objective = self.target(x, q)
        brake = point_command(x, z[:, :2], self.model.kernel).clamp_(-1.0, 1.0)
        seq, cost = self.solver.solve(x, objective, self.warm, self.scale)
        # The same braking rule overrides the scored plan in all four arms.
        self.u = torch.where(resting[:, None], brake, seq[:, 0, 0])
        self.warm[:, :, :-1] = torch.where(
            resting[:, None, None, None], self.warm[:, :, :-1], seq[:, :, 1:]
        )
        self.tick += 1
        self.last_cost = cost
        self.braking = resting
        return self.u
