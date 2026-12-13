"""Reconsider every five commands. The policy accepts images only."""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from experiments.turns.geometry import Corrected, divide, gains
from fiber.branch.bank import STRIDE, Bank, gather
from fiber.branch.features import observed, unique
from fiber.orbit.planner import Orbit
from fiber.orbit.vision import nearest

from .audit import checkpoint
from .fit import MODES, predict
from .selection import nominate


class Decide(Bank):
    def __init__(self, model, tag, fit, mix):
        super().__init__(model)
        self.tag = tag
        self.mix = mix
        net, projection, _ = checkpoint("motion" if tag == "bank" else tag, fit)
        self.net = net.eval().to(self.device)
        self.projection = projection.eval().to(self.device)

    def __call__(self, x, g, boxes, origin, tick):
        u, y, cost = super().__call__(x, g, boxes, origin, tick)
        feats = observed(x, g, boxes, origin, u, y)
        valid = unique(u)
        out = predict(self.net, feats, self.projection, self.tag)
        rank = nominate(self.tag, y, g, origin, cost, out, valid, self.mix)
        k = rank.argmax(-1, keepdim=True)
        prefix = gather(u, k)[:, 0, :STRIDE]
        phase = gather(y, k)[:, 0, STRIDE - 1, 4:6]
        return prefix, phase, k, u, rank


class Policy(Orbit):
    """One fixed motion model. No latent or temporal state moves between trials."""

    motion_only = True

    def __init__(self, tag="embed", fit=0, device="cpu", graph=True, mix=1.0):
        if tag not in ("bank", *MODES) or not (0.0 < mix <= 1.0):
            raise ValueError("Decision")
        super().__init__(fit=0, device=device, graph=graph)
        self.model = Corrected(self.model)
        self.search = Decide(self.model, tag, fit, mix)

    def reset(self, initial, goal, seed=473239):
        super().reset(initial, goal, seed)
        self.model.calibration(gains(self.boxes))
        self.boxes = divide(self.boxes)
        self.last = None
        self.opening = None

    @torch.no_grad()
    def block(self, current):
        x, g = self.observe(current)
        args = [
            torch.as_tensor(a, device=self.device, dtype=torch.float32)
            for a in (x, g, self.boxes, self.com, [self.tick])
        ]
        prefix, phase, k, choices, rank = self.query(*args)
        if self.tick == 0:
            self.opening = hashlib.sha256(choices.contiguous().cpu().numpy().tobytes()).hexdigest()
        command = prefix.contiguous().cpu().numpy().copy()
        self.last = k[:, 0].cpu().numpy().copy()
        if not torch.isfinite(rank).all() or not np.isfinite(command).all():
            raise ValueError("Nonfinite proposal")
        # Resolve the next image relative to the estimated *new* orientation.
        # Square and cross have a 90-degree visual period.
        estimated = phase.cpu().numpy()
        for tr, (co, si) in zip(self.tracks, estimated, strict=True):
            tr.phase = nearest(np.arctan2(si, co), tr.phase, 1)
        for u in command.transpose(1, 0, 2):
            self.p = self.p + 100 * self.response[0, 0] * u + self.response[1, 0] * self.v
            self.v = 100 * self.response[0, 1] * u + self.response[1, 1] * self.v
        self.tick += STRIDE
        return command
