"""Forecast a visual transition with four past command and image pairs.

The prediction never sees the new goal. The scoring step supplies the goal
only to the shared motion encoder. Negatives within each minibatch group
share a replay source. There is no source indicator in either network.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_control as core

D = 128
WIDTH = 7
CHANNELS = 8
MODES = ["commands", "coupled"]


def commands(x, mask):
    assert x.ndim == 4 and x.shape[2:] == (16, 8) and mask.shape == (x.shape[0], 8)
    return torch.asinh(5 * x.float() * mask[:, None, None])


def scale(v):
    return F.normalize(v.float(), dim=-1, eps=1.0e-5)


def similarity(y, p):
    with torch.amp.autocast("cuda", enabled=False):
        return y.float() @ p.float().transpose(-1, -2)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion = core.mlp(WIDTH * WIDTH * CHANNELS, D, 256)
        self.action = core.mlp(16 * 8 + 8, D, 256)
        self.history = core.mlp(4 * D + 16 * 8 + 8, D, 256)
        self.predict = core.mlp(3 * D + 16, D, 256)

    def observe(self, x):
        assert x.shape[-3:] == (WIDTH, WIDTH, CHANNELS)
        return scale(self.motion(x.float().flatten(-3)))

    def forecast(self, past, control, choices, mask, mode):
        n, k = choices.shape[:2]
        assert past.shape == (n, 4, WIDTH, WIDTH, CHANNELS) and control.shape == (n, 4, 4, 8)
        assert mode in MODES
        v = self.observe(past)
        if mode == "commands":
            v = v * 0
        history = commands(control.reshape(n, 1, 16, 8), mask).reshape(n, 4, 32)
        u = commands(choices, mask)
        shape = mask[:, None].expand(-1, k, -1).float()
        # Signed relations survive a common change of control convention.
        with torch.amp.autocast("cuda", enabled=False):
            relations = similarity(scale(u.reshape(n, k, 4, 32)), scale(history)[:, None])
        f = self.action(torch.cat([u.flatten(-2), shape], -1))
        z = self.history(torch.cat([history.flatten(1), v.flatten(1), mask.float()], 1))
        z = z[:, None].expand(-1, k, -1)
        return scale(self.predict(torch.cat([z, f, z * f, relations.flatten(-2)], -1)))


def loss(net, past, cmd, target, actions, mask, mode, per):
    n = len(actions)
    assert n % per == 0
    options = actions.reshape(-1, per, 16, 8).repeat_interleave(per, 0)
    forecast = net.forecast(past, cmd, options, mask, mode)
    goal = net.observe(target)
    pairs = goal.reshape(-1, per, D).repeat_interleave(per, 0)
    labels = torch.arange(n, device=actions.device) % per
    score = similarity(goal[:, None], forecast)[:, 0]
    predicted = forecast[torch.arange(n, device=actions.device), labels]
    # Predict both which command and which observed outcome. Merely
    # continuing actions cannot generate the right visual outcome.
    reverse = similarity(predicted[:, None], pairs)[:, 0]
    with torch.amp.autocast("cuda", enabled=False):
        pick = F.cross_entropy(score * 12.0, labels)
        visual = F.cross_entropy(reverse * 12.0, labels)
        align = 1.0 - (goal * predicted).sum(-1).mean()
        obj = pick + visual + 0.5 * align
        return obj, torch.stack(
            [
                pick,
                visual,
                align,
                (score.argmax(1) == labels).float().mean(),
                (reverse.argmax(1) == labels).float().mean(),
            ]
        ).detach()
