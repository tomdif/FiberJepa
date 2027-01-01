"""Learn a conditional predecessor of an observed latent in the joint world space.

One model for all training sources. A reverse step conditions on exactly
the commands of the transition. The sign and time reversal are a cold-start
initialization for the input coordinates. No physical inverse is assumed.
"""

import math

import torch
from torch.nn import functional as F


def command(u):
    assert u.ndim == 3 and u.shape[1:] == (4, 8)
    return -u.flip(1)


def step(world, now, velocity, u, mask):
    assert velocity.shape == now.shape and len(now) == len(u) == len(mask)
    a, b = world.step_twin(now, velocity, command(u), mask)
    return F.layer_norm(0.5 * (a.float() + b.float()), (now.shape[-1],))


def training_pairs(states, actions, mask, idx, t, other, visible):
    # A reversal starts at the later observation. Velocity is available
    # only from a still later observation. Never reveal the desired past.
    assert states.shape[1] == 11 and actions.shape[1] == 10
    right = states[idx, t + 1].float()
    left = states[idx, t].float()
    later = states[idx, (t + 2).clamp_max(10)].float()
    velocity = torch.where((visible & (t < 9))[:, None, None], right - later, 0.0)
    candidate = actions[idx, t].float()
    negative = actions[idx, other].float()
    return right, velocity, left, candidate, negative, mask[idx]


def objective(right, left, positive, negative, u, wrong):
    # Weight moving patches but retain a uniform background contribution.
    # The ranking term compares different commands from the same recording.
    motion = (left - right).square().mean(-1)
    weight = 0.25 + (motion / motion.mean(1, keepdim=True).clamp_min(1.0e-5)).clamp_max(8.0)
    weight = weight / weight.mean(1, keepdim=True)

    def error(value):
        return ((left - value).square().mean(-1) * weight).mean(-1)

    matched = error(positive)
    other = error(negative)
    ref = (motion * weight).mean(-1)
    valid = (u - wrong).square().sum((-1, -2)).clamp_max(1.0)
    scale = ref.detach().clamp_min(0.03)
    rank = F.softplus(4.0 * (matched - other) / scale) - math.log(2.0)
    loss = (matched / scale + 0.13 * rank * valid).mean()
    return loss, torch.stack([loss, matched.mean(), ref.mean(), other.mean()]).detach()
