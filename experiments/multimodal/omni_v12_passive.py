"""Infer changes of control convention during normal interaction.

Every hypothesis sees the same executed command and is asked to predict
the image that was actually observed. Predictions cost compute but no
additional actions. A proposed change must also predict a later outcome
before it can be used. All evidence is discarded between episodes.
"""

import itertools
import math

import torch
from torch.nn import functional as F

from . import omni_v12_recourse as search


def catalogue(d):
    """Single-plane rotations, reflections and a fixed sample of larger changes."""
    if not 1 <= d <= 8:
        raise ValueError("Unsupported actuator interface")
    candidates = {}

    def add(B):
        B = B.float()
        candidates.setdefault(tuple(B.flatten().mul(1.0e6).round().int().tolist()), B)

    eye = torch.eye(d)
    add(eye)
    add(-eye)
    for i in range(d):
        a = eye.clone()
        a[i, i] = -1
        add(a)
    for i, j in itertools.combinations(range(d), 2):
        for k in range(8):
            r = k * math.pi / 4
            c, s = round(math.cos(r), 7), round(math.sin(r), 7)
            for f in (1, -1):
                a = eye.clone()
                a[i, i] = c
                a[i, j] = s
                a[j, i] = -f * s
                a[j, j] = f * c
                add(a)
    g = torch.Generator().manual_seed(19360991)
    for _ in range(32):
        add(eye[torch.randperm(d, generator=g)] * (2 * torch.randint(2, (d,), generator=g) - 1))
    return torch.stack(list(candidates.values()))


@torch.inference_mode()
def errors(net, prev, z, q, u, maps):
    """Per-twin latent errors under a bank of command maps. Identity is first."""
    d = maps.shape[-1]
    a = (u @ maps).clamp(-1.0, 1.0)
    a = F.pad(a, (0, 8 - d))
    mask = z.new_zeros((len(a), 8))
    mask[:, :d] = 1
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=z.is_cuda):
        x, y = net.world.step_twin(z.expand(len(a), -1, -1), (z - prev).expand(len(a), -1, -1), a, mask)
    return torch.stack(
        [(F.layer_norm(t.float(), (z.shape[-1],)) - q.float()).square().mean((-2, -1)) for t in (x, y)], -1
    ).cpu()


def select(history):
    """Select by past fit and verify using only subsequent observations."""
    if len(history) < 2:
        return 0
    e = torch.stack(history).float()
    assert e.ndim == 3 and e.shape[2] == 2
    # Scale each transition relative to the unmodified forecast.
    gain = ((e[:, :1] - e) / e[:, :1].clamp_min(1.0e-6)).clamp(-1.0, 1.0)
    train = gain[:-1].mean(0).amin(-1)
    candidate = int(train.argmax())
    if candidate == 0:
        return 0
    check = gain[-1, candidate].amin()
    overall = gain[:, candidate].mean(0).amin()
    if train[candidate] > 0.16 and check > 0.08 and overall > 0.18:
        return candidate
    return 0


class Adaptive:
    def __init__(self, net, ssl):
        self.actor = search.Planner(net, ssl, "open")
        self.history = []
        self.picks = []
        self.desired = []
        self.chosen = 0

    @torch.inference_mode()
    def plan(self, current, goal, d):
        desired = self.actor.plan(current, goal, d)
        self.desired.extend(desired[0].tolist())
        z = self.actor.previous
        if not self.picks:
            self.maps = catalogue(d).to(z.device)
            self.prev = z
        elif not self.chosen:
            e = errors(self.actor.net, self.prev, self.z, z, self.issued, self.maps)
            self.history.append(e)
            self.chosen = select(self.history)
            self.prev = self.z
        self.z = z
        self.picks.append(self.chosen)
        if self.chosen == 0:
            self.issued = self.actor.last[0, :, :d]
            return desired
        self.issued = (self.actor.last[0, :, :d] @ self.maps[self.chosen].T).clamp(-1, 1)
        return self.issued[None].cpu().numpy()
