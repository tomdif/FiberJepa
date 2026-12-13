"""Deployable RGB controller with no simulator dependency."""

from __future__ import annotations

from pathlib import Path

import torch

from fiber.contour.controller import ContourPolicy
from fiber.pro.policy import Packed

from .model import load
from .search import TempoSearch


class TempoPolicy(ContourPolicy):
    """Call reset(goal_rgb) once and act(current_rgb) on each observation.

    Images have shape [batch,224,224,3] with uint8 RGB channels. The fixed
    batch size and order are retained across the episode. The default entry
    deadline of 16 leaves room for ten samples in a 25-command trial.
    """

    @torch.no_grad()
    def __init__(
        self,
        n_envs=1,
        device="cpu",
        directory="models",
        seed=0,
        *,
        method="fiber",
        predictor="aimed",
        practice="school",
        waypoints=True,
        branch=True,
        learned_branch=True,
        use_flow=True,
        use_clock=True,
        rectify=True,
        graph=True,
        rng=98257,
        entry=16,
    ):
        directory = Path(directory)
        super().__init__(
            n_envs,
            device,
            directory / f"{predictor}_{seed}.pt",
            method=method,
            rectify=rectify,
            graph=False,
            rng=rng,
            entry=entry,
        )
        if self.model.kernel.shape != (4, 2, 2):
            raise ValueError("Expected a three-tap actuator model and its inverse")

        def read(kind):
            return load(directory / practice / f"tempo_{kind}_{seed}.pt", self.device)

        flow = read("inverse") if use_flow and method != "smooth" else None
        clock = read("time") if use_clock else None
        self.search = TempoSearch(
            self.model,
            flow,
            clock,
            method=method,
            waypoints=waypoints,
            branch=branch,
            learned_branch=learned_branch,
        )
        self.solver = Packed(self.search, self.n, graph)

    def parameters(self):
        """Iterate over the learned predictor, time estimator and proposal parameters."""
        for network in (self.model, self.search.critic, self.search.flow):
            if network is not None:
                yield from network.parameters()
