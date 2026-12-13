"""Reuse nearby JEPA forecasts to steer a path along its endpoint constraint.

Every path within a search has the same requested actuator sum. Changes
between them estimate how the indirectly moved region responds to detours.
A three-coordinate ridge solve proposes a combination of those changes.
Only the ordinary forward model and final stability check rank candidates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from types import MethodType

import torch

from .placement import cost, predicted
from .shared.control import evaluate_paths, select
from .shared.planner import project
from .shared.tracker import gather
from .uncertainty import KEEP, REPEATS, perturb, pool, repeat

KEY = "secants"


@dataclass(frozen=True)
class Correction:
    count: int = 4
    ridge: float = 0.04
    reach: float = 0.6
    radius: float = 0.08
    jitter: float = 0.0
    reverse: bool = False

    def __post_init__(self):
        if self.count not in (2, 4, 6) or not 0 <= self.jitter <= 1:
            raise ValueError("Invalid allocation")
        if not (0 < self.ridge <= 1 and 0 < self.reach <= 10 and 0 < self.radius <= 1):
            raise ValueError("Expected positive damping, response range and step bound")


DEFAULT = Correction()
TRIALS = {
    "ordinary": None,
    "two": replace(DEFAULT, count=2),
    "four": DEFAULT,
    "six": replace(DEFAULT, count=6),
    "local": replace(DEFAULT, reach=0.25, ridge=0.01, radius=0.04),
    "far": replace(DEFAULT, reach=2, ridge=0.12, radius=0.16),
    "mixed": replace(DEFAULT, jitter=0.5),
    "reverse": replace(DEFAULT, reverse=True),
}


def forecast(self, x, g, h, m, view, base, bank):
    """Return the endpoint together with the unchanged placement score."""
    cfg = self.rule
    difference = (bank - base[:, None]).square().mean((-2, -1))
    influence = 1 - (1 - cfg.local_bias) * view.active[:, None]
    prior = cfg.drift * influence * difference + 0.001 * bank.square().mean((-2, -1))
    visual = evaluate_paths(self.net, self.cost_rule, x, g, m, bank)
    ref = (bank - bank[:, :1]).square().mean((-2, -1))
    prior = prior + cfg.image * influence * (visual + 0.03 * (difference - ref))
    trail = predicted(self.lens.local, view, h, bank)
    effect = cost(view, trail, cfg.keep_angle, self.preference)
    return prior + cfg.effect * view.active[:, None] * effect, trail[..., -1, 2:]


def relatives(indices, size, stride):
    """Link an elite path to the preceding parent and other children.

    Family sizes differ by one. Use the selected path itself for padding,
    which adds exactly zero to both the ridge system and the correction.
    """
    offsets = torch.arange(0, size, stride, device=indices.device)
    ids = indices[..., None] % stride + offsets
    return torch.where(ids < size, ids, indices[..., None])


def displacement(origin, target, size, turn):
    """Compare positions in visual radii and orientations on the circle."""
    x, y, c, s = origin.unbind(-1)
    u, v, a, b = target.unbind(-1)
    angle = torch.atan2(c * b - s * a, c * a + s * b)
    return torch.stack(((u - x) / size, (v - y) / size, turn * angle), -1)


def fit(delta, goal, spec):
    """Estimate regularized inverse weights while downweighting large excursions."""
    norm2 = delta.square().sum(-1, keepdim=True)
    weighted = delta / (1 + norm2 / spec.reach**2)
    eye = torch.eye(3, device=goal.device, dtype=goal.dtype)
    gram = delta.transpose(-1, -2) @ weighted + eye * spec.ridge
    solution, info = torch.linalg.solve_ex(gram, goal[..., None])
    weights = (weighted @ solution).squeeze(-1)
    valid = (info == 0) & weights.isfinite().all(-1)
    return torch.where(valid[..., None], weights, torch.zeros_like(weights))


def direction(view, bank, outcomes, indices, spec):
    """Estimate one bounded zero-sum path correction per retained candidate."""
    width = indices.shape[1]
    ids = relatives(indices, bank.shape[1], width)
    batch = torch.arange(len(bank), device=bank.device)[:, None]
    center = outcomes[batch, indices]
    others = outcomes[batch[..., None], ids]
    size = view.context[:, :1].clamp(0.07, 0.5)
    turn = view.turn[:, None].clamp(0, 1).sqrt()
    delta = displacement(center[:, :, None], others, size[..., None], turn[..., None])
    goal = displacement(center, view.goal[:, None, 2:], size, turn)
    weights = fit(delta, goal, spec)
    deviations = bank[batch[..., None], ids] - bank[batch, indices][:, :, None]
    step = (weights[..., None, None] * deviations).sum(2)
    # Remove even the small errors left by the finite projection iterations.
    step = step - step.mean(-2, keepdim=True)
    max_rms = step.square().mean(-2, keepdim=True).amax(-1, keepdim=True).sqrt()
    step = step * (spec.radius / max_rms.clamp_min(spec.radius))
    return step


def mix(step, noise, spec):
    """Replace the second through seventh groups at most. Keep broad exploration."""
    b, elite, horizon, dim = step.shape
    target = noise[None].expand(b, -1, -1, -1)
    factors = (1.0, 0.5, 1.5, 0.25, 0.75, 2.0)
    end = (1 + spec.count) * elite
    if step.is_cuda:
        # Fill constants on-device. Copying a Python tuple from the host
        # is forbidden inside a CUDA graph capture.
        scales = torch.stack([step.new_full((), f) for f in factors[: spec.count]])
    else:
        scales = step.new_tensor(factors[: spec.count])
    scales = scales.view(1, -1, 1, 1, 1)
    if spec.reverse:
        scales = -scales
    changed = (step[:, None] * scales).reshape(b, -1, horizon, dim)
    changed = changed + spec.jitter * target[:, elite:end]
    return torch.cat((target[:, :elite], changed, target[:, end:]), 1)


def refine(self, x, g, h, m, view, base, bank, noise):
    if noise.shape[:2] != (4, 128) or bank.size(1) != 129 or self.recipe.elite != 12:
        raise ValueError("Expected the 641-forecast layout")
    spec = self.secants
    scores, outcomes = forecast(self, x, g, h, m, view, base, bank)
    total = base[:, None].sum(-2, keepdim=True)
    for i, jitter in enumerate(noise[:-1].unbind(0)):
        ids = scores.argsort(dim=1, stable=True)[:, : self.recipe.elite]
        retained = gather(bank, ids)
        keep = scores.gather(1, ids)
        poses = outcomes.gather(1, ids[..., None].expand(-1, -1, 4))
        delta = jitter[None]
        if i:
            correction = direction(view, bank, outcomes, ids, spec)
            proposed = mix(correction, jitter, spec)
            # A vanished or irrelevant region must not consume search slots.
            delta = torch.lerp(delta, proposed, view.active[:, None, None, None])
        new = project(retained[:, self.parents] + delta, total)
        values, ends = forecast(self, x, g, h, m, view, base, new)
        bank = torch.cat((retained, new), 1)
        scores = torch.cat((keep, values), 1)
        outcomes = torch.cat((poses, ends), 1)
    ids = scores.argsort(dim=1, stable=True)[:, :KEEP]
    candidates = gather(bank, ids)
    near = perturb(view, self.risk, self.signs)
    checked = self.score(
        repeat(x), repeat(g), repeat(h), repeat(m), near, repeat(base), repeat(candidates)
    )
    combined = pool(scores.gather(1, ids), checked.reshape(len(x), REPEATS, KEEP), self.risk)
    return select(candidates, combined, 0.0)


def install(controller, name):
    spec = TRIALS[name]
    if spec is None:
        return controller
    who = getattr(controller, "actor", controller)
    if not hasattr(who, "risk") or hasattr(who, "secants") or who.meta["forecasts"] != 641:
        raise ValueError("Expected the unmodified pose comparison")
    who.secants = spec
    who.refine = MethodType(refine, who)
    controller.meta[KEY] = asdict(spec)
    return controller
