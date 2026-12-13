"""Sample the contact path of a point on a turning region.

A line between two possible contact locations cuts through a rotating object.
Instead, sweep a point around the measured center while the whole region
translates. The inverse image response and the existing bounded projection
translate the curves into commands. No outline or environment id is used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MethodType

import torch

from .shared.lens import unit
from .shared.parts import conjugate, product
from .shared.passage import interpolate
from .shared.planner import project
from .shared.roles import unit_angle

EXPERIMENT = "curves"
KEY = "sweep"


@dataclass(frozen=True)
class Sweep:
    slots: int = 63
    alternate: float = 0.0
    pivot: float = 0.0
    spiral: float = 0.0
    bypass: float = 0.0
    radius: float = 1.0
    turn: float = 1.0
    selective: bool = False

    def __post_init__(self):
        if type(self.slots) is not int or not 1 <= self.slots <= 63:
            raise ValueError("Leave the first two and last 64 slots alone")
        if not all(0 <= v <= 1 for v in (self.alternate, self.pivot, self.spiral, self.bypass)):
            raise ValueError("Invalid variation")
        if not 0 < self.radius <= 2 or not 0 < self.turn <= 2:
            raise ValueError("Invalid radius or turn")


TRIALS = {
    "ordinary": None,
    "arc": Sweep(),
    "both": Sweep(alternate=0.3),
    "pivot": Sweep(alternate=0.3, pivot=1.0),
    "spiral": Sweep(alternate=0.3, spiral=1.0),
    "bypass": Sweep(alternate=0.3, bypass=1.0),
    "inner": Sweep(alternate=0.3, radius=0.76),
    "outer": Sweep(alternate=0.3, radius=1.24),
    "further": Sweep(alternate=0.3, turn=1.4),
    "blend": Sweep(63, 0.3, 1.0, 1.0, 1.0),
    "half": Sweep(32, 0.3, 1.0, 1.0, 1.0),
    "selective": Sweep(63, 0.3, 1.0, 1.0, 1.0, selective=True),
}


def parameters(count, device):
    return torch.quasirandom.SobolEngine(9, scramble=True, seed=706090).draw(count).to(device)


def center_motion(offset, theta, t, pivot):
    """A straight translation or an arc around a rigid transform's fixed point.

    For rotation a and translation d, the center displacement at fraction t
    is (exp(i a t)-1)/(exp(i a)-1) times d. The sinc form handles a near zero.
    Reduce curvature near a full revolution, whose pivot is ill-conditioned.
    """
    phase = theta[..., None] * 0.5
    # sinc(x) in PyTorch has pi in its argument.
    den = torch.sinc(phase / torch.pi)
    length = t * torch.sinc(t * phase / torch.pi) / den.clamp_min(0.15)
    bend = unit_angle(((t - 1) * phase).squeeze(-1)) * length
    straight = t * offset[..., None, :]
    curved = product(bend, offset[..., None, :])
    weight = pivot[..., None] * ((den - 0.15) / 0.20).clamp(0, 1)
    return torch.lerp(straight, curved, weight)


def sweep(view, base, draw, spec):
    """Trace a near-side approach, a moving contact and an exit to the target."""
    n, steps, width = base.shape
    x, p, r = (v[:, None] for v in view.state.chunk(3, -1))
    y, q, s = (v[:, None] for v in view.goal.chunk(3, -1))
    scale = view.context[:, None, :1].clamp(0.07, 0.5)
    phi, rad, direction, speed, slip, curvature, inward, outward, pace = draw[
        None, :, :, None
    ].unbind(2)
    rot = product(s, conjugate(r))
    theta = torch.atan2(rot[..., 1:2], rot[..., :1])
    other = theta - torch.sign(theta) * (2 * torch.pi)
    angle = torch.where((direction < spec.alternate) & (theta.abs() > 1), other, theta)
    yaw = angle * spec.turn * (0.73 + 0.59 * speed)
    # The same points are available at every orientation and length scale.
    t = torch.linspace(0, 1, 7, device=base.device, dtype=base.dtype)[None, None, :, None]
    offset = q - p
    center = p[..., None, :] + center_motion(offset, angle, t, curvature * spec.pivot)
    initial = product(r, unit_angle(2 * torch.pi * phi.squeeze(-1)))
    ray = product(initial[..., None, :], unit_angle((t * yaw[..., None]).squeeze(-1)))
    radii = scale * spec.radius * (0.55 + 1.32 * rad)
    extent = radii[..., None] * (1 + spec.spiral * (0.85 * slip[..., None] - 0.6) * t)
    arc = center + extent * ray
    approach = arc[..., 0, :]
    finish = arc[..., -1, :]

    # Waypoints before and after contact can pass on either side.
    def divert(src, dst, draw):
        delta = dst - src
        normal = unit(torch.stack((-delta[..., 1], delta[..., 0]), -1))
        return (src + dst) * 0.5 + spec.bypass * scale * normal * (draw - 0.5) * 4

    points = torch.cat(
        (
            x.expand_as(approach)[..., None, :],
            divert(x, approach, inward)[..., None, :],
            arc,
            divert(finish, y, outward)[..., None, :],
            y.expand_as(finish)[..., None, :],
        ),
        -2,
    )
    rel = (points - x[..., None, :]) @ view.back[:, None]
    length = rel.diff(dim=-2).abs().amax(-1)
    wrist = 0.75 + 0.5 * pace
    contact = 1.6 - 1.1 * pace
    timing = torch.cat(
        (wrist.expand(-1, -1, 2), contact.expand(-1, -1, 6), wrist.expand(-1, -1, 2)), -1
    )
    # Ensure a positive share of time spent in an almost stationary segment.
    duration = length * timing + 0.035
    knots = duration.cumsum(-1) / duration.sum(-1, keepdim=True)
    knots = torch.cat((torch.zeros_like(knots[..., :1]), knots), -1)
    moves = interpolate(rel, knots, steps)
    mapping = view.kernel.reshape(n, 3, width, 2).sum(1)
    neutral = base - (base @ mapping) @ view.back
    return project(moves + neutral[:, None], base[:, None].sum(-2, keepdim=True))


def bank(self, x, g, m, view, base, previous):
    normal = self.standard_bank(x, g, m, view, base, previous)
    opt = self.sweep_spec
    if normal.size(1) != 129:
        raise ValueError("Use the 641-forecast recipe")
    paths = sweep(view, base, self.sweep_draw, opt)
    i = 65 - opt.slots
    if opt.selective:
        change = (view.state[..., 4:6] - view.goal[..., 4:6]).norm(dim=-1)
        paths = torch.where((change > 0.75)[:, None, None, None], paths, normal[:, i:65])
    return torch.cat((normal[:, :i], paths, normal[:, 65:]), dim=1)


def install(controller, choice):
    spec = TRIALS[choice]
    if spec is None:
        return controller
    actor = getattr(controller, "actor", controller)
    if "bank" in vars(actor) or actor.meta["forecasts"] != 641 or actor.sampling.samples != 64:
        raise ValueError("Expected the unmodified proposal set")
    actor.standard_bank = actor.bank
    actor.sweep_spec = spec
    actor.sweep_draw = parameters(spec.slots, actor.device)
    actor.bank = MethodType(bank, actor)
    controller.meta[KEY] = asdict(spec)
    return controller
