"""Calibrate visual steering from achieved goals inside an episode.

The past observation that followed each action is substituted as the goal
of the frozen policy. Compare its implied correction with the correction
that was actually executed. Share a single scalar across actuators. With
less than three observations, or poor held-out predictions, do nothing.
"""

import torch

from . import omni_v12_chord_direct as source

reference = source.reference
covariance = source.covariance
policy = source.policy
base = source.base
FITS = source.FITS
SEED = source.SEED
PREFIX = 16
WIDTH = LENGTH = 0
KINDS = ["direct", "chord", "calibrated", "shifted"]


def load():
    m, h = source.load()
    return {"chord": m["chord"]}, {"chord": h["chord"]}


def factor(explained, actual, shift):
    # Shape [batch, number of previous blocks, 4, 8].
    assert explained.shape == actual.shape and explained.ndim == 4 and explained.shape[2:] == (4, 8)
    if shift:
        actual = actual.roll(1, 1)
    x, y = explained.float(), actual.float()
    dot = lambda a, b: (a * b).sum((2, 3))
    v, w, z = dot(x, x), dot(x, y), dot(y, y)
    stats = torch.stack((v, w, z), dim=-1)
    total = stats.sum(1, keepdim=True)

    def fit(t):
        xx, xy, yy = t.unbind(2)
        # Ridge shrinks back to one, so low response stays near baseline.
        return (1 + (xy - xx) / (xx + 0.05 * (xx + yy) + 1e-6)).clamp(0.0, 3.0)

    full = fit(total).squeeze(1)
    held = fit(total - stats)
    baseline = (y - x).square().sum((1, 2, 3))
    cv = (y - held[:, :, None, None] * x).square().sum((1, 2, 3))
    allow = (x.shape[1] >= 3) & (cv < 0.85 * baseline) & (baseline > 1.0e-6)
    scale = torch.where(allow, full, torch.ones_like(full))
    return scale, torch.stack([full, baseline, cv, scale], 1)


def correct(proposal, neutral, gain):
    delta = proposal.float() - neutral.float()
    return (proposal.float() + (gain[:, None, None] - 1.0) * delta).clamp(-1.0, 1.0)


class Planner(source.Planner):
    def __init__(self, net, ssl, kind, heads):
        assert kind in KINDS
        super().__init__(net, ssl, kind if kind in ("direct", "chord") else "chord", heads)
        self.variant = kind
        self.last_query = None
        self.observed = []
        self.estimated = []

    @torch.inference_mode()
    def plan(self, x, g, axes):
        if self.variant in ("direct", "chord"):
            return super().plan(x, g, axes)
        step = self.steps
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = self.image(x)
            if step == 0:
                self.previous = z
                self.g = self.image(g)
                self.last = z.new_zeros(1, 4, 8)
            mask = z.new_zeros(1, 8)
            mask[:, :axes] = 1
            avail = z.new_full((1, 1), float(step > 0))
            if self.last_query is not None:
                past, cur, last, known, ref = self.last_query
                achieved = self.head(past, cur, z, last, mask, known, "chord")
                self.estimated.append(achieved - ref)
                self.observed.append(self.last - ref)
            args = (self.previous, z, self.last, avail)
            cmd = self.head(self.previous, z, self.g, self.last, mask, avail, "chord")
            neutral = self.head(self.previous, z, z, self.last, mask, avail, "chord")
        event = dict(
            t=step, history=bool(step), prior=cmd[0, :, :axes].tolist(), neutral=neutral[0, :, :axes].tolist()
        )
        if self.estimated:
            gain, log = factor(
                torch.stack(self.estimated, 1), torch.stack(self.observed, 1), self.variant == "shifted"
            )
            event.update(
                stats=log[0].tolist(),
                response=self.estimated[-1][0, :, :axes].tolist(),
                actual=self.observed[-1][0, :, :axes].tolist(),
            )
            cmd = correct(cmd, neutral, gain)
        if step > 0:
            self.last_query = (*args, neutral)
        self.events.append(event)
        self.steps += 4
        self.last = cmd.float()
        self.previous = z
        return self.last[:, :, :axes].contiguous().cpu().numpy()
