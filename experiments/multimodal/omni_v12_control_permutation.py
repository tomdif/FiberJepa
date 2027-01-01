"""Infer and validate a common signed relabeling from earlier unlabeled transitions.

All motion measurements and forecast scores come from one frozen JEPA. The
identity is retained until a correction passes an independent validation phase.
"""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from . import omni_v12_optic_local as core

CALIBRATE = 8
VALIDATE = 4
BLOCK = 32
CUTOFF = float(np.log(100.0))


def action(net, u, mask):
    z = torch.asinh(5.0 * u.float() * mask).flatten(-2)
    return core.scale(net.action(torch.cat((z, mask.expand(*z.shape[:-1], 8)), -1)))


def shift(a, m):
    return a @ m


def measures(net, cmd, motion, mask, maps):
    x = shift(cmd[None], maps[:, None, None])
    p = action(net, x, mask)
    scores = (motion[None] @ p.transpose(-1, -2)) * 12.0
    return scores.log_softmax(-1).diagonal(dim1=-1, dim2=-2).sum(-1)


def elementary(d):
    choices = [torch.eye(8)]
    for i in range(d):
        t = torch.eye(8)
        t[i, i] = -1
        choices.append(t)
        for j in range(i):
            t = torch.eye(8)
            t[[i, j]] = t[[j, i]]
            choices.append(t)
    return torch.stack(choices)


def propose(net, cmd, obs, mask):
    # Estimate each entry by suppressing other input and output axes.
    d = int(mask.sum())
    maps = torch.zeros(d * d, 8, 8)
    i = torch.arange(d * d)
    maps[i, i // d, i % d] = 1
    values = measures(net, cmd, obs, mask, torch.cat((maps, -maps), 0)).sum(-1)
    strength, neg = values.view(2, d, d).max(0)
    j, k = linear_sum_assignment(-strength.detach().numpy())
    model = torch.eye(8)
    model[:d, :d] = 0.0
    model[j, k] = 1 - 2 * neg[j, k].float()
    # Refine using the actual complete action sequences, also comparing
    # with the original convention. Only the calibration prefix is used.
    search = elementary(d)
    for _ in range(3):
        candidates = torch.cat((torch.eye(8)[None], model @ search))
        reward = measures(net, cmd, obs, mask, candidates).sum(1)
        model = candidates[int(reward.argmax())].clone()
    return model


@torch.inference_mode()
def decide(net, ref, u, mask):
    n = CALIBRATE + VALIDATE
    assert (
        u.shape == (n, 4, 4, 8)
        and mask.shape == (8,)
        and torch.equal(mask > 0, torch.arange(8) < int(mask.sum()))
    )
    assert ref.shape == (n, 4, 7, 7, 8)
    y = net.observe(ref)
    k = CALIBRATE
    original = torch.eye(8)
    repair = propose(net, u[:k], y[:k], mask)
    compare = measures(net, u[k:], y[k:], mask, torch.stack((original, repair)))
    advantage = compare[1] - compare[0]
    take = bool((advantage > 0).all() and advantage.sum() > CUTOFF)
    return (repair if take else original), dict(
        proposed=repair.tolist(), take=take, validation=advantage.tolist()
    )
