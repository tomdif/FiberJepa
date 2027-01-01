"""Explicitly supervise the component of an effect that depends on order.

Each pair has identical commands and two observed endpoints. Subtracting
the two predicted directions eliminates any function of the starting
image or unordered command statistics. All supervision comes from RGB
and executed actions. Test-time prediction needs only one sequence.
"""

import torch
from torch.nn import functional as F

from . import omni_v12_motion_latent as model


def differences(x):
    assert x.shape[1] == 4
    return x[:, ::2].float() - x[:, 1::2].float()


def distance(p, g):
    # At identical endpoints no ordering information is available. Keep
    # the sample in the ordinary loss, with zero derivative here.
    with torch.amp.autocast("cuda", enabled=False):
        dp, dg = differences(p), differences(g)
        norm = dg.norm(dim=-1)
        available = norm.detach() > 1.0e-5
        cs = F.cosine_similarity(dp, dg, dim=-1, eps=1.0e-4)
        return ((1 - cs) * available).mean()


def loss(net, now, goals, cmd, mask, mode):
    n = len(now)
    assert goals.shape == (n, 4, 112, 112, 3) and mode in ("ordinary", "ordered")
    z = net.encoder(torch.cat([now[:, None], goals], 1).flatten(0, 1)).float().reshape(n, 5, -1)
    target = model.observed(z[:, 0:1].expand(-1, 4, -1), z[:, 1:], "change")
    pred = net.forecast(z[:, 0], cmd, mask)
    with torch.amp.autocast("cuda", enabled=False):
        y = target @ pred.transpose(-2, -1)
        labels = torch.arange(4, device=now.device).expand(n, -1)
        ce = F.cross_entropy(y.transpose(-1, -2) * 16, labels)
        align = 1.0 - y.diagonal(dim1=1, dim2=2).mean()
        correct = (y.argmax(-1) == labels).float().mean()
        odd = distance(pred, target)
        loss = ce + 0.5 * align + (0.5 * odd if mode == "ordered" else 0.0)
        return loss, torch.stack([ce, align, correct, odd]).detach()
