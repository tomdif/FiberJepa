"""Track the parts of the image affected directly and indirectly by a path.

The two regions are inferred on every request. This is one common motion
model and one calibration layer for every pair of images, with a continuous
estimate of the reliability of this approximation.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn

from .interaction import response, shape
from .local import Local
from .parts import Parts, conjugate, product
from .roles import Roles, choose, pose, unit_angle


def inverse(matrix, penalty=0.0001):
    """Regularized minimum-norm right inverse for two image coordinates."""
    a, b = matrix.unbind(-1)
    aa = (a * a).sum(-1, keepdim=True) + penalty
    ab = (a * b).sum(-1, keepdim=True)
    bb = (b * b).sum(-1, keepdim=True) + penalty
    den = aa * bb - ab.square()
    return torch.stack(((bb * a - ab * b) / den, (aa * b - ab * a) / den), -2)


class View(NamedTuple):
    state: torch.Tensor
    goal: torch.Tensor
    context: torch.Tensor
    kernel: torch.Tensor
    back: torch.Tensor
    certainty: torch.Tensor
    active: torch.Tensor
    turn: torch.Tensor
    mass: torch.Tensor
    goal_trust: torch.Tensor


def reliability(confidence):
    """Smoothly attenuate geometric estimates when calibration is uncertain."""
    p = confidence.clamp(0.0, 1.0).square()
    return p.square() / (p.square() + 0.30**4)


class Lens(nn.Module):
    """An action-conditioned predictor of the pose and orientation of a region."""

    def __init__(self, colors):
        super().__init__()
        self.measure = Parts(colors)
        self.roles = Roles()
        self.local = Local()

    def read(self, now, goal):
        b = len(now)
        evidence = self.measure(torch.cat((now, goal)))
        ids = self.roles.identify(evidence)
        first, last = ids.chunk(2)
        q0, q1 = evidence.chunk(2)
        c0, c1 = self.roles.confidence(evidence).chunk(2)
        # Use one color correspondence for both views. If only one view is
        # reliable, that view also specifies what to look for in the other.
        indices = torch.where((c1 > c0)[:, None], last, first)
        observed = choose(torch.stack((q0, q1), 1), indices)
        z = pose(observed)
        context = shape(observed[:, 0])
        kernel = self.roles.kernel(evidence)
        a0, a1 = kernel.chunk(2)
        combined = (c0 + c1).clamp_min(1e-5)
        k = (a0 * c0[:, None, None] + a1 * c1[:, None, None]) / combined[:, None, None]
        back = inverse(k.view(b, 3, 5, 2).sum(1))
        mass = observed[..., 0]
        present = mass.amin((1, 2)) > 1.5
        confidence = (c0 * c1).sqrt()
        turn = observed[:, :, 1, 8:10].norm(dim=-1).amin(1).clamp(0, 1)
        return View(
            z[:, 0],
            z[:, 1],
            context,
            k,
            back,
            confidence,
            reliability(confidence) * present,
            turn,
            mass,
            reliability(c1),
        )

    def forecast(self, view, h, bank):
        n = bank.shape[1]
        start = view.state[:, None].expand(-1, n, -1)
        context = view.context[:, None].expand(-1, n, -1)
        positions = response(start, h[:, None].expand(-1, n, -1, -1), bank, view.kernel[:, None])
        return self.local.rollout(start, context, positions)

    @staticmethod
    def cost(view, out):
        dif = out - view.goal[:, None]
        scale = view.context[:, :1].clamp(0.07, 0.5)
        q = dif[..., :2].square().sum(-1)
        rigid = dif[..., 2:4].square().sum(-1)
        turn = dif[..., 4:6].square().sum(-1) * view.turn[:, None]
        return (0.45 * q + rigid) / scale.square() + turn

    @staticmethod
    def adjust(view, h, base, strength):
        """Update the total before constructing any alternatives."""
        out = response(view.state, h, base, view.kernel)[..., -1, :]
        gap = view.goal[..., :2] - out
        amount = (gap[:, None] @ view.back).clamp(-1, 1) * view.active[:, None, None]
        return (base + amount * strength / base.shape[1]).clamp(-1, 1)


def lattice(n):
    """Low-discrepancy parameters for sampling intervention points."""
    generator = torch.quasirandom.SobolEngine(5, scramble=True, seed=726313)
    return generator.draw(n)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(0.001)


def detours(view, base, draw):
    """Try passing through the same local point in the two observed poses.

    Sample positions in the frame of the affected region. Interpolate a
    correction in cumulative control space and require it to vanish at both
    boundaries. A bounded projection is applied by the caller.
    """
    b, t, d = base.shape
    start, goal = view.state, view.goal
    a, p, r = start.chunk(3, -1)
    g, q, s = goal.chunk(3, -1)
    travel = unit(p - q)
    delta = product(s, conjugate(r))
    phi, spread, side, t1, t2 = draw.unbind(-1)
    vector = unit_angle(2 * torch.pi * phi)
    # Mix directions relative to the measured translation with directions
    # relative to the principal orientation. Include near and far passes.
    ref = torch.where(
        (side[None, :, None] > 0.5) & (travel.norm(dim=-1)[:, None, None] > 0.2),
        travel[:, None],
        r[:, None],
    )
    extent = view.context[:, :1, None] * (0.5 + 1.65 * spread[None, :, None])
    offset = product(ref, vector[None]) * extent
    src = p[:, None] + offset
    dst = q[:, None] + product(delta[:, None], offset)
    # Express the two desired offsets relative to constant-speed movement.
    tau1 = 0.16 + 0.27 * t1
    tau2 = 0.57 + 0.27 * t2
    e1 = src - a[:, None] - (g - a)[:, None] * tau1[None, :, None]
    e2 = dst - a[:, None] - (g - a)[:, None] * tau2[None, :, None]
    d1 = e1 @ view.back
    d2 = e2 @ view.back
    u = torch.arange(t + 1, device=base.device, dtype=base.dtype) / t
    a1, a2 = tau1[:, None], tau2[:, None]
    f1 = torch.minimum(u / a1, (a2 - u) / (a2 - a1)).clamp(0, 1)
    f2 = torch.minimum((u - a1) / (a2 - a1), (1 - u) / (1 - a2)).clamp(0, 1)
    bias = (
        d1[:, :, None] * f1.diff()[None, :, :, None] + d2[:, :, None] * f2.diff()[None, :, :, None]
    )
    # Retain changes along actuator axes invisible to the 2D approximation.
    variation = base - base.mean(-2, keepdim=True)
    mapping = view.kernel.view(b, 3, d, 2).sum(1)
    neutral = base - (variation @ mapping) @ view.back
    return neutral[:, None] + bias
