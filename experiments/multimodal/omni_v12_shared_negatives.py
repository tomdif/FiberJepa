"""Matched alternatives remove correlations available from the initial scene alone."""

import torch
from torch.nn import functional as F

from . import omni_v12_motion_latent as model


def assign(actions, mode):
    """Use every action four times with the same positive in both assignments.

    A row has four observed futures after an identical history. Sort these rows
    in blocks of four from the same replay source. In the mixed assignment,
    alternatives come from a cyclic diagonal across rows. In the shared
    assignment they all come from the current row. The j-th observed target
    is always paired with the j-th command in its choice set.
    """
    n = len(actions)
    assert n % 4 == 0 and actions.shape[1:] == (4, 16, 8) and mode in ("mixed", "shared")
    i = torch.arange(n, device=actions.device)[:, None, None]
    j = torch.arange(4, device=actions.device)
    src = (i // 4) * 4 + (i + j - j[:, None]) % 4 if mode == "mixed" else i.expand(n, 4, 4)
    return actions[src, j]


def loss(net, now, goals, cmd, mask, mode):
    n = len(now)
    assert goals.shape == (n, 4, 112, 112, 3)
    z = net.encoder(torch.cat([now[:, None], goals], 1).flatten(0, 1)).float().reshape(n, 5, -1)
    start = z[:, 0].repeat_interleave(4, 0)
    target = model.observed(start, z[:, 1:].flatten(0, 1), "change")
    options = assign(cmd, mode).flatten(0, 1)
    p = net.forecast(start, options, mask.repeat_interleave(4, 0))
    score = model.latent_scores(p, target)
    labels = torch.arange(n * 4, device=score.device) % 4
    with torch.amp.autocast("cuda", enabled=False):
        ce = F.cross_entropy(score * 16, labels)
        align = 1 - score.gather(1, labels[:, None]).mean()
        correct = (score.argmax(1) == labels).float().mean()
        return ce + 0.5 * align, torch.stack([ce, align, correct]).detach()
