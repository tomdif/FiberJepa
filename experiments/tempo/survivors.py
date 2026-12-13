"""Predict the result of replanning, given one of the surviving open-loop paths.

The frozen predictor supplies the path, the input contains no measured
future. Training predicts visual embeddings at +1, +3 and +6 under future
replanning. A second output estimates when the controller will first
settle. At deployment all the lookahead states have already been forecast
for the normal two rounds of search.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from fiber.pro.model import local
from fiber.pro.search import error, pick, unit
from fiber.tempo.features import axes, features
from fiber.tempo.model import Layer
from fiber.tempo.search import TempoSearch

from .arrival import EXTRA, inputs

HORIZON = 14
TIMES = (1, 3, 6)
STAGES = len(TIMES)
LATENT = 32
EARLY = 9
LATE = 22
BINS = LATE - EARLY + 1
OUT = Path("models/survivors")


def context(x, goal, boxes, left):
    """A goal-relative scene description shared by every candidate in one row."""
    state = inputs(x, goal, boxes)
    t = left.float().expand(x.shape[:-1])[..., None]
    return torch.cat((state, t / 16, (16 - t) / 8), -1)


def describe(x, goal, boxes, forecast, left):
    """Summarize the predicted motion in coordinates that stay fixed along a path.

    There is one additional candidate dimension in forecast, followed by
    horizon and state. Neither goal pusher position nor future images enter.
    """
    y = forecast[..., :15]
    v, mirror = axes(x, goal)
    v, mirror = v[..., None, None, :], mirror[..., None, None, :]
    x, g = x[..., None, None, :], goal[..., None, None, :]
    finger, obj, t = y[..., :2], y[..., 2:4], y[..., 4:6]
    arm = finger - obj
    remain = g[..., 2:4] - obj

    def vec(delta):
        return local(delta, v) * mirror

    turn = local(t, x[..., 4:6]) * mirror
    angle = local(t, g[..., 4:6]) * mirror
    dist, yaw = error(y, g)
    gap = torch.maximum(dist / 8.25, yaw / 0.33)
    # Projecting a command onto the previous saturated direction can leave
    # little room for correction on one axis even if the other is free.
    coast = 4.87 * y[..., 6:8] - 0.03 * y[..., 8:10]
    transit = (arm + coast + 22.0 * unit(remain)).abs().amax(-1) / 17.8
    push = remain.abs().amax(-1) / 17.8
    tick = torch.arange(1, HORIZON + 1, device=y.device)
    delay = (left[..., None, None] - tick).expand_as(dist)
    motion = y[..., 12:14].norm(dim=-1) + 18 * y[..., 14].abs()
    block = boxes[..., None, None, :].unflatten(-1, (2, 4))
    q = (local(arm, t)[..., None, :] - block[..., :2]).abs() - block[..., 2:]
    surface = q.clamp_min(0).norm(dim=-1) + q.amax(-1).clamp_max(0) - 6.56
    slack = 111.5 - (finger - 111.5).abs().amax(-1)
    return torch.cat(
        (
            vec(y[..., 6:8]),
            vec(y[..., 10:12]) / 17.8,
            vec(y[..., 12:14]) / 17.8,
            vec(arm) / 70.0,
            vec(arm).clamp(-35, 35) / 35.0,
            vec(remain) / 80.0,
            vec(remain).clamp(-18, 18) / 18.0,
            vec(finger - x[..., :2]) / 96.0,
            turn,
            angle,
            surface.clamp(-8, 28) / 14.0,
            torch.stack(
                (
                    y[..., 14] * mirror[..., 1] * 3,
                    (motion / 5).clamp_max(1),
                    motion / 18,
                    (gap - 1).clamp(-1, 1),
                    gap / 10,
                    ((dist - 8.25) / 8).clamp(-1, 1),
                    ((yaw - 0.33) / 0.33).clamp(-1, 1),
                    slack.clamp_max(24) / 24,
                    transit / 6,
                    push / 6,
                    (delay - transit - push).clamp(-6, 6) / 4,
                    (delay - push).clamp(-4, 4) / 4,
                    delay / 10,
                    (delay >= 0).float(),
                ),
                -1,
            ),
        ),
        -1,
    )


CHANNELS = 36


class Continuation(nn.Module):
    """Distribution of visual entry time under subsequent receding-horizon control."""

    def __init__(self, width=192, depth=4):
        super().__init__()
        self.piece = nn.Sequential(nn.Linear(CHANNELS, 40), nn.SiLU(), nn.Linear(40, 24))
        self.scene = nn.Sequential(nn.Linear(features() + EXTRA + 2, width), Layer(width))
        self.path = nn.Linear(24 * HORIZON, width)
        self.net = nn.Sequential(*[Layer(width) for _ in range(depth)], nn.LayerNorm(width))
        self.latent = nn.Linear(width, STAGES * LATENT)
        self.predict = nn.Sequential(
            nn.Linear(width + STAGES * LATENT, 128), nn.SiLU(), nn.Linear(128, BINS)
        )
        self.register_buffer("delays", torch.arange(EARLY, LATE + 1, dtype=torch.float32) - 16.0)

    def forward(self, scene, path):
        z = self.scene(scene) + self.path(self.piece(path).flatten(-2))
        h = self.net(z)
        code = self.latent(h)
        return self.predict(torch.cat((h, code), -1)), code

    def risk(self, scores, penalty=3.0):
        """Expected delay plus a fixed cost for missing the original entry window."""
        losses = self.delays + penalty * (self.delays > 0).float()
        return (scores.softmax(-1) * losses).sum(-1)


def read(tag, seed, device, folder=OUT):
    record = torch.load(folder / f"{tag}_{seed}.pt", map_location="cpu", weights_only=True)
    if record["tag"] != tag or record["seed"] != seed or record["step"] != record["steps"]:
        raise ValueError("Expected a complete continuation checkpoint")
    model = Continuation(**record["config"])
    model.load_state_dict(record["model"])
    return model.to(device).requires_grad_(False).eval()


class Rerank(TempoSearch):
    """Rerank a subset of the same forecasts. No new path or rollout calls."""

    def adjust(self, x, g, a, score):
        b = len(x)
        short = score.topk(self.limit, dim=1, largest=False)
        y = self.predicted.view(b, self.n, self.h, -1)
        y = pick(y, short.indices)
        left = self.left.expand(b)
        boxes = self.boxes(b)
        z = context(x, g, boxes, left)
        paths = describe(x, g, boxes, y, left)
        logits, _ = self.selector(z[:, None], paths)
        q = self.selector.risk(logits, self.penalty)
        # Centering on the best original path leaves its cost unchanged.
        # A path outside the shortlist can never become the winner.
        adjust = (q - q[:, :1]) * self.weight
        apply = (left > 0) & (left >= self.minimum) & (left <= self.maximum)
        corrected = short.values + torch.where(apply[:, None], adjust, 0.0)
        return score.scatter(1, short.indices, corrected)

    def cost(self, x, g, a, scale):
        score = super().cost(x, g, a, scale)
        self.round += 1
        if self.round == 1 and not self.both:
            return score
        return self.adjust(x, g, a, score)

    def __call__(self, x, g, warm, scale):
        self.round = 0
        return super().__call__(x, g, warm, scale)
