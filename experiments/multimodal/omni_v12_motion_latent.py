"""Compare predicting a visual embedding with predicting its change.

The encoder is shared by the two endpoints and the action-conditioned
predictor sees only the first endpoint and each candidate command sequence.
A dot product tests whether a predicted direction matches the measurement.
The same score also ranks proposals at decision time.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_response_net as visual

D = visual.D
LENGTH = 16
MODES = ["endpoint", "change"]


def candidate_groups(cmd, per):
    n = len(cmd)
    assert n % per == 0 and cmd.shape[1:] == (LENGTH, 8)
    return cmd.reshape(-1, per, LENGTH, 8).repeat_interleave(per, 0)


def observed(z, g, mode):
    assert z.shape == g.shape and mode in MODES
    target = g.float() if mode == "endpoint" else g.float() - z.float()
    return F.normalize(target, dim=-1, eps=1.0e-5)


def latent_scores(p, target):
    with torch.amp.autocast("cuda", enabled=False):
        return (p.float() * target[:, None].float()).sum(-1)


class Predict(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = visual.spatial()
        self.commands = visual.core.mlp(LENGTH * 8 + 8, D, 384)
        self.context = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.SiLU())
        self.response = visual.core.mlp(D * 3, D, 384)

    def forecast(self, z, cmd, mask):
        n, k = cmd.shape[:2]
        assert cmd.shape == (n, k, LENGTH, 8) and mask.shape == (n, 8)
        active = mask[:, None].expand(-1, k, -1).float()
        u = torch.asinh(5.0 * cmd.float() * active[:, :, None])
        intent = self.commands(torch.cat((u.flatten(2), active), dim=-1))
        scene = self.context(z)[:, None].expand(-1, k, -1)
        value = self.response(torch.cat((scene, intent, scene * intent), dim=-1))
        return F.normalize(value.float(), dim=-1, eps=1.0e-5)


def loss(net, frames, cmd, mask, mode, per):
    assert frames.shape[1:] == (2, 112, 112, 3)
    z, g = net.encoder(frames.flatten(0, 1)).float().reshape(len(frames), 2, D).unbind(1)
    options = candidate_groups(cmd, per)
    est = net.forecast(z, options, mask)
    goal = observed(z, g, mode)
    dot = latent_scores(est, goal)
    labels = torch.arange(len(z), device=z.device) % per
    with torch.amp.autocast("cuda", enabled=False):
        score = F.cross_entropy(dot * 16.0, labels)
        align = 1.0 - dot.gather(1, labels[:, None]).mean()
        scale = torch.cat((z, g), -1).reshape(-1, per, D * 2).std(1, unbiased=False)
        spread = F.relu(0.5 - scale).mean()
        total = score + align * 0.5 + spread * 0.5
        match = (dot.argmax(1) == labels).float().mean()
        return total, torch.stack([score, align, spread, match]).detach()
