"""Compare frozen command distributions across three joint training seeds.

One fixed mixture per arm, with the original action output kept separate.
A second reference uses the history-only Laplace scales of the same actor.
"""

import numpy as np
import torch

from . import omni_v12_energy_center as center
from . import omni_v12_energy_repeat as repeat


def noise(device):
    # Each component sees eight equally spaced Laplace quantiles.
    rng = np.random.default_rng(888671)
    u = (rng.random((8, 4, 8)).argsort(0).astype(np.float64) + 0.5) / 8.0 - 0.5
    value = -np.sign(u) * np.log1p(-2 * np.abs(u))
    return torch.from_numpy(value.astype(np.float32)).to(device)


def bounded_prior(point, width, mask):
    deviation = noise(point.device)[None] * width.float()[:, None] * mask[:, None, None]
    v = (point.float()[:, None] + deviation).clamp(-1, 1)
    return center.project(v, point.float())


def scores(commands, u, target, mask):
    # Energy score of an equal mixture of the original point mass and
    # the eight candidates. Also report the two unmixed scores.
    fit, gap = repeat.actor.model.parts(u, target, mask)
    distance = repeat.actor.model.parts(u, commands, mask)[0]
    point = (
        torch.linalg.vector_norm(((target - commands) * mask[:, None]).flatten(1), dim=1)
        / (mask.sum(1) * 4.0).sqrt()
    )
    energy = fit - gap
    mixture = 0.5 * (fit + point) - 0.25 * gap - 0.25 * distance
    return torch.stack([point, energy, mixture], 1)


def predict(heads, before, now, goal, prev, mask, valid):
    actor = repeat.actor
    net = heads["chord"]
    f = actor.model.features(net, before, now, goal, prev, mask, valid)
    width = net.estimate(prev, mask, valid)[1].float()
    with torch.amp.autocast("cuda", enabled=False):
        raw = heads["energy"](*f)
        cmd, learned = center.forecast(f[1], raw)
        naive = bounded_prior(cmd, width, mask)
    assert cmd is f[1]
    return cmd, learned, naive, width
