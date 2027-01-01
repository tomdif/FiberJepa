"""Describe an unlabeled route by the slow components of its action path.

Image endpoints alone must explain action averages and their changes
over the entire intervening trajectory. No action history, command
target or future length can enter this visual path estimator. A separate
local actor can use the estimate alongside recent visual and command
history. The plain condition shares the architecture but zeros out both
the path loss and the path input.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_innovation_net as prior

visual = prior.visual
core = prior.core
advance = prior.advance
K = prior.K
AXES = prior.AXES
D = prior.D
MODES = ["chord", "plain"]


def moments(future, h):
    # Four cosine moments at relative rather than absolute time.
    n = len(h)
    assert future.shape == (n, 8, 4, 8)
    u = future.flatten(1, 2).float()
    with torch.amp.autocast("cuda", enabled=False):
        l = h.float()[:, None, None] * K
        i = torch.arange(32, device=u.device)[None, None]
        m = torch.arange(4, device=u.device)[None, :, None]
        basis = torch.cos(torch.pi * m * (i + 0.5) / l) * (i < l).float() / l
        return basis @ u


class Model(prior.Model):
    def __init__(self):
        super().__init__()
        self.route = core.mlp(3 * D + AXES, 32, 512)

    def path(self, now, goal, mask):
        x = torch.cat([now, goal, goal - now, mask], 1)
        return self.route(x).float().reshape(-1, 4, 8).tanh() * mask[:, None, :]

    def steer(self, ctx, now, goal, mask, estimate, kind):
        mean, scale = [x.detach() for x in estimate]
        route = self.path(now, goal, mask)
        if kind in ("plain", "muted"):
            features = torch.zeros_like(route)
        elif kind == "inverted":
            features = -route
        elif kind == "chord":
            features = route
        else:
            raise ValueError(kind)
        cond = torch.cat([ctx, goal, goal - now, features.flatten(1) * 6], 1)
        delta = self.inverse(cond).float().reshape(-1, K, AXES).tanh()
        cmd = (mean + delta * (2 * scale).clamp(max=1.0)).clamp(-1.0, 1.0) * mask[:, None]
        return cmd, route

    def forward(self, before, now, goal, previous, mask, visible, kind):
        ctx, _, _ = self.local(before, now, previous, mask, visible)
        return self.steer(ctx, now, goal, mask, self.estimate(previous, mask, visible), kind)[0]


def match(pred, target, mask, groups):
    # Each source, path frequency and active axis has the same weight.
    z = target.view(groups, -1, 4, 8)
    scale = z.square().mean(1, keepdim=True).sqrt().clamp_min(0.06)
    residual = (pred - target) / scale.expand_as(z).flatten(0, 1)
    loss = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none", beta=0.4)
    return ((loss.mean(1) * mask).sum(1) / mask.sum(1).clamp_min(1.0)).mean()


imitation = prior.imitation
prior_loss = prior.prior_loss


def loss(net, images, prev, future, mask, valid, h, groups, kind):
    u = future[:, 0]
    n = len(images)
    assert n % groups == 0 and n // groups >= 2
    shift = (n, 1, 1, 1, 3)
    x = (
        images.float() * torch.empty(shift, device=u.device).uniform_(0.97, 1.03)
        + torch.empty(shift, device=u.device).uniform_(-2.0, 2.0)
    ).clamp(0, 255)
    before, now, near, goal = net.encoder(x.flatten(0, 1)).float().reshape(n, 4, D).unbind(1)
    ctx, b, j = net.local(before, now, prev, mask, valid)
    estimate = net.estimate(prev, mask, valid)
    a, route = net.steer(ctx, now, goal, mask, estimate, kind)
    short, local = net.steer(ctx, now, near, mask, estimate, kind)
    nll = prior_loss(*estimate, u, mask, valid)
    with torch.amp.autocast("cuda", enabled=False):
        # Compare actual and swapped command policies at fixed observations.
        nxt = advance(now, b, j, u)
        other = u.reshape(groups, -1, K, AXES).roll(1, 1).flatten(0, 1)
        wrong = advance(now, b, j, other)
        goal_loss = imitation(a, u, mask, groups)
        near_loss = imitation(short, u, mask, groups)
        desired = near.detach()
        scale = 0.05 + (desired - now.detach()).square().mean(-1)
        err = (nxt - desired).square().mean(-1) / scale
        alt = (wrong - desired).square().mean(-1) / scale
        contrast = F.softplus(5 * (err - alt)).mean()
        spread = F.relu(0.48 - now.reshape(groups, -1, D).std(1, unbiased=False)).mean()
        aim = match(route, moments(future, h), mask, groups)
        here = match(local, moments(future, torch.ones_like(h)), mask, groups)
        weight = 0.55 if kind == "chord" else 0.0
        objective = (
            weight * (aim + 0.35 * here)
            + 0.1 * nll
            + goal_loss
            + 0.65 * near_loss
            + 0.28 * err.mean()
            + 0.04 * contrast
            + 0.4 * spread
        )
        return objective, torch.stack(
            [goal_loss, near_loss, err.mean(), (err < alt).float().mean(), spread, nll, aim, here]
        ).detach()
