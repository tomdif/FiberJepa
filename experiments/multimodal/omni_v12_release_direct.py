"""Detect whether action history suppresses response to a changed target.

A comparison of action norms alone confounds goal steering and drift.
Hold the observation fixed and measure the change in the issued block
when the current image is substituted for the requested target. Repeat
that intervention with history masked using the training convention.
"""

import torch

from . import omni_v12_chord_direct as source

reference = source.reference
covariance = source.covariance
policy = source.policy
base = source.base
FITS = source.FITS
SEED = source.SEED
PREFIX = 8
WIDTH = LENGTH = 0
KINDS = ["direct", "chord", "release", "strength", "empty"]


def load():
    m, h = source.load()
    return {"chord": m["chord"]}, {"chord": h["chord"]}


def compare(conditioned, stay, fresh, still):
    # Squared sensitivities of one block to one change of the goal.
    return (conditioned - stay).float().square().sum((1, 2)), (fresh - still).float().square().sum((1, 2))


def intervene(distances, sensitivity):
    assert len(distances) == len(sensitivity)
    if len(distances) < 3:
        return False
    stalled = min(distances[-2:]) >= 0.98 * min(distances[:-2])
    blocked = all(4 * x < y for x, y in sensitivity[-2:])
    return bool(stalled and blocked)


def magnitude(x, y):
    factor = y.float().norm(dim=(1, 2)) / x.float().norm(dim=(1, 2)).clamp_min(1.0e-6)
    return (x.float() * factor[:, None, None]).clamp(-1.0, 1.0)


class Planner(source.Planner):
    def __init__(self, net, ssl, kind, heads):
        assert kind in KINDS
        super().__init__(net, ssl, kind if kind in ("direct", "chord") else "chord", heads)
        self.variant = kind
        self.distances = []
        self.sensitivity = []

    @torch.inference_mode()
    def plan(self, x, g, axes):
        if self.variant in ("direct", "chord"):
            return super().plan(x, g, axes)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = self.image(x)
            if not self.steps:
                self.previous = z
                self.g = self.image(g)
                self.last = z.new_zeros(1, 4, 8)
            mask = z.new_zeros(1, 8)
            mask[:, :axes] = 1.0
            valid = z.new_full((1, 1), float(bool(self.steps)))
            null = z.new_zeros(1, 1)
            ask = lambda goal, visible: self.head(self.previous, z, goal, self.last, mask, visible, "chord")
            original = ask(self.g, valid)
            same = ask(z, valid)
            fresh = ask(self.g, null)
            still = ask(z, null)
        self.distances.append(float((z - self.g).float().square().mean()))
        v, w = compare(original, same, fresh, still)
        self.sensitivity.append((float(v[0]), float(w[0])))
        switch = intervene(self.distances, self.sensitivity)
        cmd = original
        if self.variant == "empty" or (switch and self.variant == "release"):
            cmd = fresh
        elif switch:
            cmd = magnitude(original, fresh)
        self.events.append(
            dict(
                t=self.steps,
                history=bool(self.steps),
                distance=self.distances[-1],
                sensitivity=self.sensitivity[-1],
                switch=switch,
                choices=[a[0, :, :axes].tolist() for a in (original, same, fresh, still)],
            )
        )
        self.steps += 4
        self.previous = z
        self.last = cmd.float()
        return self.last[:, :, :axes].contiguous().cpu().numpy()
