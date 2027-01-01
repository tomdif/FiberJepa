"""A common latent world with an explicit local control response.

The next visual feature is predicted as a drift plus responses to the
command's mean and slope. At every decision the inverse policy can see a
damped least-squares estimate of a command that would approach the visual
goal. That estimate is detached during training. The action loss cannot
reassign the predictor's responses to another meaning.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_control as core

D = 192
K = 4
AXES = 8
MODES = ["response", "blind"]


def spatial():
    net = core.SpatialEncoder(dim=D, visual="coherence")

    def replace(m):
        for name, child in m.named_children():
            if isinstance(child, nn.BatchNorm2d):
                setattr(m, name, nn.GroupNorm(8, child.num_features))
            else:
                replace(child)

    replace(net)
    return net


def features(u):
    assert u.shape[-2:] == (4, 8)
    t = u.new_tensor([-1.0, -1 / 3, 1 / 3, 1.0])
    return torch.cat((u.mean(-2), (u * t[:, None]).mean(-2)), -1)


def project(J, dz, mask):
    assert J.shape == (len(dz), 16, dz.size(-1)) and mask.shape == (len(J), 8)
    with torch.amp.autocast("cuda", enabled=False):
        active = mask.float().repeat(1, 2)
        a = J.float() * active[:, :, None]
        gram = a @ a.transpose(1, 2)
        ridge = 0.1 * gram.diagonal(dim1=1, dim2=2).sum(-1) / active.sum(-1).clamp_min(1) + 0.01
        matrix = gram + torch.diag_embed(ridge[:, None].expand(-1, 16))
        rhs = a @ dz.float()[:, :, None]
        estimate = torch.linalg.solve_ex(matrix, rhs, check_errors=False).result.squeeze(2)
        return estimate * active


def advance(cur, bias, response, u):
    return cur + bias + (response * features(u)[:, :, None]).sum(1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = spatial()
        # Inputs shared by dynamics and goal policy. No environment key.
        n = 2 * D + K * AXES + AXES + 1
        self.dynamics = core.mlp(n, 17 * D, 384)
        self.inverse = core.mlp(n + 2 * D + 32, 4 * 8, 640)

    def local(self, before, now, previous, mask, visible):
        assert visible.shape == (len(now), 1)
        ctx = torch.cat(
            [
                now,
                (now - before) * visible,
                (previous * mask[:, None]).flatten(1) * 3 * visible,
                mask,
                visible,
            ],
            1,
        )
        block = self.dynamics(ctx).float().reshape(len(now), 17, D)
        return ctx, block[:, 0], block[:, 1:] * mask[:, :, None].repeat(1, 2, 1)

    def actor(self, ctx, now, goal, bias, J, mask, kind):
        with torch.no_grad():
            # Distinguish the requested movement from the response
            # needed just to cancel recent drift.
            dz = goal - now
            both = project(J.repeat(2, 1, 1), torch.cat([dz, -bias]), mask.repeat(2, 1))
            extras = torch.cat(both.chunk(2), 1).asinh()
            if kind == "blind":
                extras = torch.zeros_like(extras)
            elif kind == "opposite":
                extras = -extras
            elif kind != "response":
                raise ValueError("unknown inverse variant")
        cond = torch.cat([ctx, goal, goal - now, extras * 4], -1)
        return self.inverse(cond).float().reshape(len(now), 4, 8).tanh() * mask[:, None]

    def forward(self, before, now, goal, previous, mask, visible, kind):
        ctx, b, j = self.local(before, now, previous, mask, visible)
        return self.actor(ctx, now, goal, b, j, mask, kind)


def imitation(pred, target, mask, groups):
    n = pred.shape[0] // groups
    # Equal participation for each replay source and each valid axis.
    y = target.detach().view(groups, n, K, AXES)
    unit = y.square().mean((1, 2), keepdim=True).sqrt().clamp_min(0.05)
    scale = unit.expand_as(y).flatten(0, 1)
    r = (pred - target) / scale
    absolute = F.smooth_l1_loss(r, torch.zeros_like(r), beta=0.33, reduction="none").mean(1)
    mean = r.mean(1)
    integral = F.smooth_l1_loss(mean, torch.zeros_like(mean), beta=0.2, reduction="none")
    return (((absolute + 0.9 * integral) * mask).sum(1) / mask.sum(1).clamp_min(1.0)).mean()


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
    a = net.actor(ctx, now, goal, b, j, mask, kind)
    short = net.actor(ctx, now, near, b, j, mask, kind)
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
        objective = goal_loss + 0.65 * near_loss + 0.28 * err.mean() + 0.04 * contrast + 0.4 * spread
        return objective, torch.stack(
            [goal_loss, near_loss, err.mean(), (err < alt).float().mean(), spread]
        ).detach()
