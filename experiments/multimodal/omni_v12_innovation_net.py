"""Learn a common command prior, then use visual changes to steer it.

A small history-only network predicts a Laplace location and scale for
each future command. The action head's residual is measured in those
units. Missing history always gives the full range. The action head
cannot manipulate the learned uncertainty to make its job easier.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_response_net as visual

core = visual.core
advance = visual.advance
D = visual.D
AXES = visual.AXES
K = visual.K
MODES = ["innovation"]


class Model(visual.Model):
    def __init__(self):
        super().__init__()
        self.prior = core.mlp(2 * K * AXES + AXES, 2 * K * AXES, 192)
        # Last-command continuation is the initial estimate.
        torch.nn.init.zeros_(self.prior[-1].weight)
        torch.nn.init.zeros_(self.prior[-1].bias)

    def estimate(self, previous, mask, visible):
        prev = previous.float() * mask[:, None, :] * visible.view(-1, 1, 1)
        anchor = prev[:, -1:, :]
        inp = torch.cat([prev.flatten(1), 3 * (prev - anchor).flatten(1), mask], 1)
        shift, raw = self.prior(inp).float().view(-1, 2, K, AXES).unbind(1)
        keep = visible.view(-1, 1, 1)
        mean = (anchor + shift).clamp(-1.0, 1.0) * keep * mask[:, None, :]
        # No evidence gives zero mean and full visual authority.
        scale = (F.softplus(raw - 1.5) + 0.005) * keep + 0.5 * (1.0 - keep)
        return mean, scale

    def correct(self, ctx, now, goal, mask, valid, estimate, kind):
        mean, scale = [v.detach() for v in estimate]
        delta = self.actor(ctx, now, goal, None, None, mask, "blind")
        if kind == "inertia":
            delta = delta * (1.0 - valid.view(-1, 1, 1))
        elif kind == "unscaled":
            scale = 0.5 * torch.ones_like(scale)
        elif kind != "innovation":
            raise ValueError(kind)
        return (mean + delta * (2 * scale).clamp(max=1.0)).clamp(-1.0, 1.0) * mask[:, None, :]

    def actor(self, ctx, now, goal, bias, J, mask, kind):
        assert kind == "blind"
        cond = torch.cat([ctx, goal, goal - now, goal.new_zeros(len(now), 32)], 1)
        return self.inverse(cond).float().reshape(len(now), K, AXES).tanh() * mask[:, None, :]

    def forward(self, before, now, goal, previous, mask, visible, kind):
        ctx, _, _ = self.local(before, now, previous, mask, visible)
        return self.correct(ctx, now, goal, mask, visible, self.estimate(previous, mask, visible), kind)


def prior_loss(mean, scale, target, mask, visible):
    d = (mean - target).abs() / scale + scale.log()
    weights = mask * visible
    each = (d.mean(1) * weights).sum(1) / mask.sum(1).clamp_min(1.0)
    return each.sum() / visible.sum().clamp_min(1.0)


imitation = visual.imitation


def loss(net, images, prev, u, mask, valid, groups, kind):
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
    a = net.correct(ctx, now, goal, mask, valid, estimate, kind)
    short = net.correct(ctx, now, near, mask, valid, estimate, kind)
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
        objective = (
            0.1 * nll + goal_loss + 0.65 * near_loss + 0.28 * err.mean() + 0.04 * contrast + 0.4 * spread
        )
        return objective, torch.stack(
            [goal_loss, near_loss, err.mean(), (err < alt).float().mean(), spread, nll]
        ).detach()
