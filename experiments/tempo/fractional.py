"""Read mixed boundary pixels in the transfer task's fixed RGB palette."""

from __future__ import annotations

import torch

from fiber.contour.pose import PhaseSensor


def coverage(rgb, mode="soft"):
    r, g, b = rgb.float().unbind(-1)
    chroma = b - r
    # A neutral edge vanishes in both channels. At full coverage the two
    # blue fingertip colors have second differences of 80 and 81. The
    # block colors have second differences of 0 and 1.
    finger = ((r + b - 2.0 * g - 0.012 * chroma) / 78.5).clamp(0.0, 1.0)
    finger = torch.where(finger < 0.018, 0.0, finger)
    block = ((chroma - 170.0 * finger) / 35.0).clamp(0.0, 1.0)
    block = torch.minimum(block, 1.0 - finger)
    block = torch.minimum(block, (255.0 - b) / 71.0)
    block = torch.where(block < 0.045, 0.0, block)
    if mode == "edge":
        block = ((block - 0.20) / 0.6).clamp(0.0, 1.0)
        finger = ((finger - 0.20) / 0.6).clamp(0.0, 1.0)
    if mode == "trim":
        finger = ((finger - 0.095) / 0.81).clamp(0.0, 1.0)
    if mode == "hard":
        block = ((chroma > 17) & (chroma < 66) & (r < 190) & (b < 228)).float()
        finger = (chroma > 78).float()
    return finger, block


def center(mask, axis):
    mass = mask.sum((1, 2)).clamp_min(1.0)
    x = (mask.sum(1) * axis).sum(1) / mass
    y = (mask.sum(2) * axis).sum(1) / mass
    return torch.stack([x, y], -1)


class Fractional(PhaseSensor):
    """Use the existing relative phase readout with continuous pixel masses."""

    def __init__(self, device, mode="soft"):
        super().__init__(self.centers, device)
        self.mode = mode

    def centers(self, rgb):
        p, b = coverage(rgb, self.mode)
        axis = self.coord - 111.5
        xy = center(b, axis)
        distance = (axis - xy[:, 0:1]).square()[:, None, :] + (axis - xy[:, 1:2]).square()[
            :, :, None
        ]
        b = b * (distance <= 42.0**2)
        self.block = b
        return torch.cat([center(p, axis), center(b, axis)], -1) + 111.5

    def moments(self, im, z):
        x = (self.coord - z[:, 2:3]) / 22.0
        y = (self.coord - z[:, 3:4]) / 22.0

        def powers(q):
            return torch.stack([torch.ones_like(q), q, q.square(), q**3, q**4], -1)

        m = powers(y).transpose(-1, -2) @ (self.block @ powers(x))
        m = m / m[:, 0:1, 0:1].clamp_min(1.0)
        return torch.stack(
            [
                torch.stack([m[:, 0, 3] + m[:, 2, 1], m[:, 3, 0] + m[:, 1, 2]], -1),
                torch.stack([m[:, 0, 2] - m[:, 2, 0], 2 * m[:, 1, 1]], -1),
                torch.stack([m[:, 0, 3] - 3 * m[:, 2, 1], 3 * m[:, 1, 2] - m[:, 3, 0]], -1),
                torch.stack(
                    [m[:, 0, 4] - 6 * m[:, 2, 2] + m[:, 4, 0], 4 * (m[:, 1, 3] - m[:, 3, 1])], -1
                ),
            ],
            -2,
        )


def edges(geometry, count=18):
    """Choose points away from corners and the internal join of two rectangles."""
    boxes = geometry[:, 2:10].reshape(-1, 2, 4)
    centers, radii = boxes[:, :, :2], boxes[:, :, 2:]
    normal = geometry.new_tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    tangent = torch.stack((-normal[:, 1], normal[:, 0]), -1)

    def span(axis):
        return (axis[None, None].abs() * radii[:, :, None]).sum(-1, keepdim=True)

    rim = centers[:, :, None] + normal * span(normal)
    distance = torch.linspace(-1.0, 1.0, count, device=geometry.device) * (
        span(tangent) - 2.2
    ).clamp_min(0.01)
    points = rim[..., None, :] + distance[..., None] * tangent[:, None, :]
    gap = (points - centers.flip(1)[:, :, None, None]).abs() - radii.flip(1)[:, :, None, None]
    valid = gap.clamp_min(0.0).norm(dim=-1) > 3.0
    # Distance along the normal changes by -distance * angle after centering.
    samples = torch.arange(-6, 7, device=geometry.device, dtype=geometry.dtype) * 0.5
    probes = points[..., None, :] + normal[:, None, None, :] * samples[:, None]
    return probes.flatten(1, 2), distance.flatten(1, 2), valid.float().flatten(1, 2)


def adjust(mask, z, measurements):
    """Estimate orientation from edge slopes with a separate intercept per side."""
    from torch.nn import functional as F

    from fiber.pro.model import rot
    from fiber.pro.search import circle

    probes, ruler, weight = measurements
    pixels = z[:, None, None, None, 2:4] + rot(probes, z[:, None, None, None, 4:6])
    grid = (pixels.flatten(1, 2) - 111.5) / 112.0
    signals = F.grid_sample(mask[:, None], grid, align_corners=False)
    occupancy = ((signals[:, 0] - 0.5).sum(-1) * 0.5).reshape_as(ruler)
    # Require a transition from interior to exterior. A short or occluded
    # side contributes little leverage. Estimate the slope robustly.
    agree = (signals[:, 0, :, 0] - signals[:, 0, :, -1]).reshape_as(ruler).clamp(0.0, 1.0)
    gate = weight * agree

    def project(w):
        center = (ruler * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True).clamp_min(0.01)
        dx = center - ruler
        num = (dx * w * occupancy).sum((-1, -2))
        den = (w * dx.square()).sum((-1, -2))
        return (num / den.clamp_min(200.0)).clamp(-0.065, 0.065), dx

    angle, dx = project(gate)
    residual = occupancy - dx * angle[:, None, None]
    residual = residual - (residual * gate).sum(-1, keepdim=True) / gate.sum(
        -1, keepdim=True
    ).clamp_min(0.1)
    angle, _ = project(gate / (1.0 + (residual / 0.30).square()))
    return torch.cat([z[:, :4], rot(z[:, 4:6], circle(angle[:, None]))], -1)


class Slopes(Fractional):
    def calibrate(self, goals, geometry):
        super().calibrate(goals, geometry)
        self.samples = edges(geometry)

    def __call__(self, rgb):
        z = super().__call__(rgb)
        return adjust(self.block, z, self.samples)


class Compass(Fractional):
    """Use the reference edges to set absolute angle and moments to track changes."""

    def __init__(self, device, mode="edge", blend=0.0):
        super().__init__(device, mode)
        self.blend = blend

    def calibrate(self, goals, geometry):
        super().calibrate(goals, geometry)
        self.samples = edges(geometry)
        z = super().__call__(goals)
        self.phase = adjust(self.block, z, self.samples)[:, 4:6]

    def __call__(self, rgb):
        from fiber.pro.search import unit

        z = super().__call__(rgb)
        if self.blend == 0.0:
            return z
        absolute = adjust(self.block, z, self.samples)
        angle = unit(torch.lerp(z[:, 4:6], absolute[:, 4:6], self.blend))
        return torch.cat([z[:, :4], angle], -1)


def sensor(device, key):
    from fiber.pro.optics import Moments

    if key == "baseline":
        return PhaseSensor(Moments(device, trim=42), device)
    if key in ("slopes", "lines"):
        return Slopes(device, "edge" if key == "slopes" else "soft")
    if key in ("compass", "blend", "trim"):
        return Compass(device, "trim" if key == "trim" else "edge", 0.35 if key == "blend" else 0.0)
    if key in ("soft", "hard", "edge"):
        return Fractional(device, key)
    raise ValueError(key)
