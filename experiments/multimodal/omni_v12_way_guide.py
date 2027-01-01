"""Estimate the next visual state on a trajectory to a requested image.

One action-conditioned predictor and a goal-conditioned predictor share
the latent coordinates. The latter sees only information available at
deployment. Both can be evaluated on exactly the same current image.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_control as core

D = 256
A = 8
K = 4
H = 5
KINDS = ("direct", "via", "project", "terminal", "self")


def group(module):
    for k, layer in module.named_children():
        if isinstance(layer, nn.BatchNorm2d):
            setattr(module, k, nn.GroupNorm(8, layer.num_features))
        else:
            group(layer)


def remap(old, new, n):
    # Insert zero columns for the three newly available command axes.
    new.copy_(F.pad(old.reshape(len(old), n, 5), (0, 3)).flatten(1))


class Guide(core.DirectJEPA):
    def __init__(self):
        super().__init__(axes=A, chunk=K, history=H, dim=D, visual="coherence")
        group(self.encoder)
        self.guide = core.mlp(3 * D + H * A, D, 512)
        nn.init.zeros_(self.guide[-1].weight)
        nn.init.zeros_(self.guide[-1].bias)

    @torch.no_grad()
    def inherit(self, parent):
        assert (parent.axes, parent.history, parent.chunk) == (5, 5, 5)
        self.encoder.load_state_dict(parent.encoder.state_dict())
        for z, g, offset in [(self.inverse, parent.inverse, 3 * D), (self.predict, parent.predict, D)]:
            z[0].weight[:, :offset].copy_(g[0].weight[:, :offset])
            z[0].bias.copy_(g[0].bias)
            z[1:-1].load_state_dict(g[1:-1].state_dict())
        remap(parent.inverse[0].weight[:, 3 * D :], self.inverse[0].weight[:, 3 * D :], H)
        x, y = self.inverse[-1], parent.inverse[-1]
        x.weight.view(K, A, -1)[:, :5].copy_(y.weight[: K * 5].view(K, 5, -1))
        x.bias.view(K, A)[:, :5].copy_(y.bias[: K * 5].view(K, 5))
        old, new = parent.predict[0].weight, self.predict[0].weight
        remap(old[:, D : D + K * 5], new[:, D : D + K * A], K)
        remap(old[:, D + 25 :], new[:, D + K * A :], H)
        self.predict[-1].load_state_dict(parent.predict[-1].state_dict())

    def waypoint(self, z, goal, past):
        inp = torch.cat((z, goal, goal - z, 3 * past.flatten(1)), 1)
        return F.layer_norm(z + self.guide(inp).float(), (D,))


def proposal(net, z, g, prev, mask):
    b = net.waypoint(z, g, prev)
    a = net.commands(z, g, prev) * mask
    u = net.commands(z, b, prev) * mask
    return b, a, u


def select(net, z, g, prev, mask, mode):
    if mode not in KINDS:
        raise ValueError(mode)
    if mode == "direct":
        return net.commands(z, g, prev) * mask, None
    b, a, u = proposal(net, z, g, prev, mask)
    if mode == "via":
        return u, None
    # Candidate points along the line connecting a direct solution and
    # the local inverse, including a conservative extrapolation each way.
    t = torch.linspace(-0.5, 1.5, 9, device=z.device)
    plans = (a[:, None] + t[None, :, None, None] * (u - a)[:, None]).clamp(-1.0, 1.0)
    ends = net.next_state(
        z.repeat_interleave(9, 0), plans.flatten(0, 1), prev.repeat_interleave(9, 0)
    ).unflatten(0, (-1, 9))
    desired = g if mode == "terminal" else b
    err = (ends - desired[:, None]).square().mean(-1)
    # Penalize predicted movement away from the direct plan in the same metric.
    trust = (ends - ends[:, 2:3]).square().mean(-1)
    score = err + 0.5 * trust
    j = score.argmin(1)
    action = plans[torch.arange(len(z), device=z.device), j]
    return action, (j, err, trust, a, u)
