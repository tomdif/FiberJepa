"""Test per-episode timing, with one clock query on the current observation.

All candidates in the same environment are charged at the same deadline.
The rest of the criterion is deliberately kept identical to Tempo's
registered scoring code. Check parity with the "control" tag.
"""

import torch

from fiber.pro.model import rot
from fiber.pro.policy import Packed
from fiber.pro.search import error, unit
from fiber.tempo.controller import TempoPolicy
from fiber.tempo.features import encode
from fiber.tempo.search import TempoSearch

LEVELS = {"low": 0.03, "middle": 0.15, "high": 0.45, "slide": 0.40, "fast": 0.12, "control": 0.0}


def window(tag, nominal, prob):
    """Choose the nominal or a later entry target, using only current features."""
    threshold = LEVELS[tag]
    base = nominal.expand(len(prob), 1)
    if tag == "control":
        return torch.where(base > 0, base.clamp_max(16), 14.0)
    if tag in ("slide", "fast"):
        # Earliest horizon estimated to have enough chance of entry.
        crossed = prob >= threshold
        step = 1 + crossed.long().argmax(-1, keepdim=True)
        step = torch.where(crossed.any(-1, keepdim=True), step, 17)
        choice = step.float().maximum(base).minimum(base + 5)
    else:
        chance = prob.gather(1, (base.long() - 1).clamp(0, 15))
        choice = torch.where((base > 0) & (chance >= threshold), base, base + 5)
    return torch.where(base > 16, 14.0, choice)


@torch.no_grad()
def adaptive(count, seed, tag):
    p = TempoPolicy(count, "cuda", seed=seed, rectify=False, graph=False)
    p.search = Adaptive(p.model, p.search.flow, p.search.critic)
    p.search.tag = tag
    p.solver = Packed(p.search, count, True)
    return p


class Adaptive(TempoSearch):
    """Arrival error, contact side, overhang, time and the predicted chance of delay."""

    def __call__(self, x, g, warm, scale):
        nominal = self.left
        p = self.critic(encode(x, g, self.boxes(len(x)))).sigmoid()
        self.left = window(self.tag, nominal, p)
        try:
            return super().__call__(x, g, warm, scale)
        finally:
            self.left = nominal

    def remaining(self, y, g):
        b = len(y)
        future = y[:, :, self.steps, :]
        goal = g[:, None, None]
        z = encode(future, goal, self.boxes(b)[:, None, None])
        prob = self.critic(z).sigmoid()
        dist, turn = error(y, goal)
        # Later commands are not charged for exiting after an early predicted
        # stop. The deployed controller will brake as soon as it sees entry.
        arrived = ((dist <= 8.25) & (turn < 0.33)).float().cumsum(-1)[:, :, self.steps] > 0
        mid = self.steps + 1
        left = self.left - mid
        visible = (left > 0).float() * self.ws
        k = left.clamp(1, 16).long() - 1
        chance = prob.gather(-1, k[:, None, :, None].expand(*prob.shape[:-1], 1)).squeeze(-1)
        misses = 1.0 - chance
        more = 1.0 - prob[..., -1]
        steps = (1.0 - prob).sum(-1) + 4.0 * more
        score = steps + 5.5 * misses
        # The clock already includes all time to the selected intermediate
        # state. Arrival earlier than that is always preferable.
        score = torch.where(arrived, 0.0, score)
        return (score * visible[:, None]).sum(-1) / visible.sum(-1, keepdim=True).clamp_min(0.25)

    def cost(self, x, g, a, scale):
        # The scale argument is shared with the original controller. Here
        # the angle penalty has a fixed conversion into image units.
        b, n = a.shape[:2]
        start = x[:, None].expand(-1, n, -1)
        self.predicted = self.m.rollout(start.flatten(0, 1), a.flatten(0, 1))
        y = self.predicted.view(b, n, self.h, -1)
        target = g[:, None, None]
        dist, angle = error(y, target)
        a0 = angle / 0.337
        d0 = dist / 8.45
        gap = torch.maximum(d0, a0)
        combined = (dist.square() + (24.5 * angle).square()).sqrt()
        corners = y[..., None, 2:4] + rot(self.m.rim.view(b, n, 1, 6, 2), y[..., None, 4:6])
        over = ((corners - 111.5).abs().amax((-1, -2)) - 109.4).clamp_min(0.0)
        move = y[..., 12:14].norm(dim=-1) + 20.0 * y[..., 14].abs()
        shift = target[..., 2:4] - y[..., 2:4]
        bearing = unit(shift)
        arm = y[..., :2] - y[..., 2:4]
        late = self.times - self.left[:, :, None].clamp(1.0, self.h)
        weight = (1.0 - late).clamp(0.0, 1.0)
        reach = (arm + bearing * 24.0).abs().amax(-1)
        forward = (arm * bearing).sum(-1)
        pressure = ((reach - 18.0).clamp_min(0.0) + 0.32 * (forward + 3.0).clamp_min(0.0)) * (
            dist / 32.0
        ).clamp_max(1.0)
        raw = 0.54 * gap * 8.4 + 0.46 * combined
        gain = (1.17 - gap).clamp(0.0, 0.46) * 28.0
        wait = 0.23 * pressure
        q = raw - gain + 3.1 * over + wait + 0.21 * over.cumsum(-1)
        moved = (y[..., 2:4] - x[:, None, None, 2:4]).norm(dim=-1)
        idle = (1.0 - moved / 12.0).clamp_min(0.0).cumsum(-1)
        k, early, delay = 1.13, 0.64, 23.0
        total = q + k * self.times + 0.055 * move + late.clamp_min(0.0) * delay + early * idle
        score = total.amin(-1) + 0.33 * (q * weight).sum(-1) / weight.sum(-1)

        if self.critic is not None:
            score = score + 11.5 * self.remaining(y, g)
        return score
