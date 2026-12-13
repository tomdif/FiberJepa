"""Align an inverse policy to the first visible motion of the object.

The clock of a useful push starts at an event. A distant finger can take
many free commands to reach the same event. The proposal learns where the
finger should approach, how to get there and what to do when contact begins.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional as F

from fiber.pro.model import local
from fiber.pro.search import unit
from fiber.tempo.features import axes, commands, coordinates, features
from fiber.tempo.model import Inverse

from .arrival import EXTRA, inputs

H = 14
POST = 10
OUT = Path("models/impact")


def direct_time(x, anchor):
    """Unrounded direct transit estimate under the common three-tap response."""
    coast = x[..., 6:8] * 4.87 - x[..., 8:10] * 0.03
    distance = (anchor - x[..., :2] - coast).abs().amax(-1)
    return (distance + 4.87) / 17.8


def pack(x, goal, anchor, midpoint, previous, k, duration, follow):
    """28 coordinates. The two time variables do not rotate with the table."""
    count = k[..., None].clamp_min(1)
    center = torch.lerp(x[..., :2], anchor, (count // 2) / count)
    offset = anchor - x[..., 2:4]
    curve = torch.where(count > 1, midpoint - center, 0.0)
    prior = torch.where(k[..., None] > 0, previous, 0.0)
    rel = torch.stack([offset / 23.0, curve / 18.0, prior], -2)
    encoded = coordinates(torch.cat([rel, follow], -2), *axes(x, goal))
    extra = k - direct_time(x, anchor)
    clock = torch.stack([extra / 1.45, (duration - k - 4.0) / 4.0], -1)
    return torch.cat([encoded[..., :3, :].flatten(-2), clock, encoded[..., 3:, :].flatten(-2)], -1)


def unpack(x, goal, z):
    basis, mirror = axes(x, goal)
    vectors = torch.cat([z[..., :6], z[..., 8:]], -1).unflatten(-1, (3 + POST, 2))
    world = commands(vectors, basis, mirror)
    anchor = x[..., 2:4] + 23.0 * world[..., 0, :]
    bend = 18.0 * world[..., 1, :]
    delay = 1.45 * z[..., 6]
    return anchor, bend, world[..., 2, :], delay, world[..., 3:, :]


def response(x, k, kernel):
    """Carry from two past commands and the endpoint Jacobian of each free tap."""
    index = torch.arange(H, device=x.device)
    age = k[..., None] - index
    carry = x[..., 6:8] @ kernel[1] + x[..., 8:10] @ kernel[2]
    carry = torch.where((k > 1)[..., None], carry + x[..., 6:8] @ kernel[2], carry)
    carry = torch.where((k > 0)[..., None], carry, 0.0)
    cum = kernel[:3].cumsum(0)
    weights = cum[(age - 1).clamp(0, 2)]
    weights = torch.where((age > 0)[..., None, None], weights, 0.0)
    return carry, weights


def free_path(x, anchor, bend, prior, k, kernel, straight=False):
    """Restore the requested first-contact location under a bounded free response.

    The per-axis residual is distributed in proportion to available headroom.
    Off-diagonal effects are included in the residual. This step uses the
    diagonal sensitivity to assign corrections. Clipping can leave residual
    error, particularly for an unreachable deadline.
    """
    t = torch.arange(H, device=x.device)
    active = (t < k[..., None])[..., None]
    count = k.clamp_min(1)[..., None]
    carry, weights = response(x, k, kernel)
    want = anchor - x[..., :2] - carry
    diag = weights.diagonal(dim1=-2, dim2=-1)
    avg = want / diag.sum(-2).clamp_min(0.01)
    path = avg[..., None, :]
    if not straight:
        mid = (count // 2).clamp_min(1)
        first = bend / (mid * 17.8)
        last = -bend / ((count - mid).clamp_min(1) * 17.8)
        path = path + torch.where((t < mid)[..., None], first[..., None, :], last[..., None, :])
        path = torch.where((t == (k[..., None] - 1))[..., None], prior[..., None, :], path)
    path = torch.where(active, path.clamp(-1.0, 1.0), 0.0)
    for _ in range(2):
        reached = (path[..., None] * weights).sum((-3, -2))
        error = want - reached
        room = (1.0 - error.sign()[..., None, :] * path) * active
        amount = (room * diag).sum(-2).clamp_min(1.0e-5)
        fraction = (error / amount).clamp(-1.0, 1.0)
        path = (path + fraction[..., None, :] * room).clamp(-1.0, 1.0)
    return path


def decode(x, goal, z, kernel, *, rush=0.0, boost=1.19, straight=False):
    anchor, bend, prior, delay, post = unpack(x, goal, z)
    distance = direct_time(x, anchor)
    k = (distance + delay - rush).round().long().clamp(0, H - 1)
    approach = free_path(x, anchor, bend, prior, k, kernel, straight=straight)
    # Preserve the placement command immediately preceding the visible tap.
    # Only the contact sequence itself receives the additional gain.
    index = torch.arange(H, device=x.device) - k[..., None]
    pad = F.pad(post, (0, 0, 0, 1))
    after = pad.gather(-2, index.clamp(0, POST)[..., None].expand(*index.shape, 2))
    return torch.where((index < 0)[..., None], approach, (boost * after).clamp(-1.0, 1.0))


class Impact(Inverse):
    def __init__(self):
        super().__init__(features() + EXTRA, width=256, depth=4, steps=H)

    def draw(self, x, g, boxes, noise, n):
        context = self.context(inputs(x, g, boxes))[:, None]
        z = noise
        for i in range(n):
            t = torch.full_like(z[..., :1], (i + 0.1) / n)
            z = z + self.velocity(context, z, t) / n
        return z


def read(seed, device, out=OUT):
    data = torch.load(out / f"impact_{seed}.pt", map_location="cpu", weights_only=True)
    if data["kind"] != "impact" or data["step"] + 1 != data["steps"] or data["seed"] != seed:
        raise ValueError("Expected a completed event-aligned proposal model")
    model = Impact()
    model.load_state_dict(data["model"])
    return model.eval().requires_grad_(False).to(device)


class Propose:
    """Replace part or all of the original flow. The proposal count stays fixed."""

    def __init__(self, prior, model, kernel, fraction=1.0, suffix=True, gate=None, **kwargs):
        self.prior, self.model, self.kernel = prior, model, kernel
        self.fraction, self.suffix = fraction, suffix
        self.kwargs = kwargs
        self.gate = gate

    def sample(self, x, g, boxes, noise, n):
        count = noise.shape[1]
        if count == 1 and not self.suffix:
            return self.prior.sample(x, g, boxes, noise, n)
        m = max(1, round(count * self.fraction))
        z = self.model.draw(x, g, boxes, noise[:, :m], n)
        a = decode(x[:, None], g[:, None], z, self.kernel, **self.kwargs)
        # Tempo scales raw proposals uniformly by this factor before clipping.
        # Here the free prefix was already corrected with the command bounds.
        proposed = a / 1.23
        if self.gate:
            # Keep the old proposals for the closer rows. This evaluates
            # both generators for m slots but still scores only m paths.
            p, o = x[:, :2], x[:, 2:4]
            coast = p + x[:, 6:8] * 4.87 - x[:, 8:10] * 0.03
            axis = unit(g[:, 2:4] - o)
            front = ((coast - o) * axis).sum(-1)
            approach = (coast - o + axis * 22.0).abs().amax(-1)
            ob = boxes.unflatten(-1, (2, 4))
            rel = local(p - o, x[:, 4:6])[:, None] - ob[:, :, :2]
            gap = (rel.abs() - ob[:, :, 2:]).clamp_min(0.0).norm(dim=-1).amin(-1) - 6.56
            activate = {
                "far": gap > 20,
                "ahead": (gap > 16) & (front > 0),
                "long": (gap > 16) & (approach > 79.0),
            }[self.gate]
            old = self.prior.sample(x, g, boxes, noise, n)
            update = torch.where(activate[:, None, None, None], proposed, old[:, :m])
            return torch.cat([update, old[:, m:]], 1)
        if m == count:
            return proposed
        other = self.prior.sample(x, g, boxes, noise[:, m:], n)
        return torch.cat([proposed, other], 1)
