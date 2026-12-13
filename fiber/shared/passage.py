"""Act through an intermediate region, then reach the visual destination.

All geometric features are extracted by the same trained attention model.
Each route is returned to the fiber of the shared inverse controller.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .control import evaluate_paths, select
from .interface import controls, history, images
from .lens import unit
from .model import BLOCK
from .parts import conjugate, product
from .planner import project
from .roles import unit_angle
from .tracker import Plan, Strategy, gather, rescue


@dataclass(frozen=True)
class Search(Strategy):
    approach: int = 80
    reuse: bool = True
    keep_angle: float = 1.0
    local_bias: float = 0.2
    robust: float = 0.0
    free: bool = False
    persistence: float = 0.0
    after: int = 25
    agreement: float = 1.0
    stalled: bool = False
    focus: bool = False
    feedback: float = 0.0
    start: int = 25

    def __post_init__(self):
        super().__post_init__()
        if self.span != BLOCK or self.approach < 0 or self.keep_angle < 0 or self.robust < 0:
            raise ValueError("Approach parameters")
        if self.persistence < 0 or self.after < 0 or not 0 <= self.agreement <= 1:
            raise ValueError("Feedback strength or time")
        if self.feedback < 0 or self.start < 0:
            raise ValueError("Visual feedback")
        if not 0 <= self.local_bias <= 1:
            raise ValueError("Local bias")
        if self.reuse and self.bends == 0:
            raise ValueError("Need one slot for the previous route")

    def size(self):
        return super().size() + self.approach


def sustain(path, history, rule, elapsed, measured, active):
    """Retarget an unresolved move when an actuator keeps requesting effort.

    Increase only the first block. An opposing or weak pair of requests gets
    little or no boost. The gain increases as the time left for action falls.
    This changes the common control sum before the alternatives are generated.
    """
    if not rule.persistence or elapsed < rule.after:
        return path
    recent = history.mean(1)
    fresh = path[:, :BLOCK].mean(1)
    agree = (recent * fresh).clamp(min=0)
    gate = agree / (agree + 0.012)
    boost = rule.persistence * (BLOCK / path.size(1)) ** 0.5
    change = boost * fresh * (1 + rule.agreement * (gate - 1))
    if rule.stalled:
        # Training aligns the first coordinates with average control. Extra
        # effort is useful only along an axis that did not respond. Attenuate
        # this heuristic where the regional calibration already corrects it.
        shortfall = recent * (recent - measured)
        gain = (shortfall / (recent.square() + 0.002)).clamp(0, 1)
        change = change * gain * (1 - active[:, None]).square()
    if rule.focus:
        strength = agree / agree.amax(dim=-1, keepdim=True).clamp_min(0.002)
        change = change * strength
    first = (path[:, :BLOCK] + change[:, None]).clamp(-1, 1)
    return torch.cat((first, path[:, BLOCK:]), dim=1)


def lead(x, m, base, active, net, cfg, elapsed):
    """Distinguish action needed to move from action proposed to stand still.

    Predict at the same observation and history under two image targets. The
    common bias cancels in the difference. Amplify only this difference after
    the first deadline, with a smaller gain where direct calibration works.
    """
    if not cfg.feedback or elapsed < cfg.start:
        return base
    n = base.shape[1] // BLOCK
    left = x.new_full((len(x), 1), n)
    stay, _ = net.propose(x, x, m, left)
    direction = base[:, :BLOCK] - stay
    scale = cfg.feedback * (1 - active[:, None, None]).square()
    first = (base[:, :BLOCK] + scale * direction).clamp(-1, 1)
    return torch.cat((first, base[:, BLOCK:]), 1)


def draws(n):
    return torch.quasirandom.SobolEngine(9, scramble=True, seed=496173).draw(n)


def interpolate(points, times, n):
    """Linear route with adaptive durations. Return its per-step changes."""
    t = torch.arange(n + 1, dtype=points.dtype, device=points.device) / n
    weight = ((t - times[..., :-1, None]) / times.diff(dim=-1)[..., None]).clamp(0, 1)
    return (weight.transpose(-1, -2) @ points.diff(dim=-2)).diff(dim=-2)


def approaches(view, base, params):
    """Propose locally anchored paths with free time allocation per leg.

    A partial rotation interpolates between a translating waypoint and
    one fixed in the rotating region. An earlier bend can skirt the near side.
    Proposals span both short corrections and traversals of the full image.
    """
    b, t, d = base.shape
    a, p, r = [x[:, None, :] for x in view.state.chunk(3, -1)]
    g, q, s = [x[:, None, :] for x in view.goal.chunk(3, -1)]
    radius = view.context[:, None, :1]
    angle, length, side, yaw, slide, bend, reach, speed, finish = params[None, :, :, None].unbind(2)
    backwards = unit(p - q)
    regular = (side < 0.6) & (backwards.norm(dim=-1, keepdim=True) > 0.1)
    ref = torch.where(regular, backwards, r)
    phi = (angle - 0.5) * torch.where(regular, torch.pi * 1.1, torch.pi * 2)
    direction = product(ref, unit_angle(phi.squeeze(-1)))
    offset = direction * radius * (0.3 + 1.75 * length)
    turn = product(s, conjugate(r))
    arc = torch.atan2(turn[..., 1:2], turn[..., :1]) * (yaw * 1.25)
    other = product(offset, unit_angle(arc.squeeze(-1)))
    in_point = p + offset
    out_point = q + other + radius * direction * (slide - 0.6)
    # Moving directly toward an offset can cross the object too early.
    diff = in_point - a
    left = torch.stack((-diff[..., 1], diff[..., 0]), -1)
    via = a + diff * 0.6 + radius * unit(left) * (bend - 0.5) * 4 * (reach > 0.4)
    # Allocate time by path length in control units, with variation in the
    # fraction reserved for the final movement back to the requested image.
    start = a.expand_as(via)
    stop = g.expand_as(via)
    points = torch.stack((start, via, in_point, out_point, stop), -2)
    rel = (points - start[..., None, :]) @ view.back[:, None]
    lengths = rel.diff(dim=-2).abs().amax(-1)
    pace = torch.cat(
        (1.3 - speed * 0.6, 1.3 - speed * 0.6, 0.65 + speed * 0.85, 0.45 + 1.2 * finish), -1
    )
    shares = 0.4 + lengths * pace
    knots = shares.cumsum(-1) / shares.sum(-1, keepdim=True)
    knots = torch.cat((torch.zeros_like(knots[..., :1]), knots), -1)
    moves = interpolate(rel, knots, t)
    # Preserve components outside the span of the inferred image response.
    mapping = view.kernel.view(b, 3, d, 2).sum(1)
    neutral = base - (base @ mapping) @ view.back
    return neutral[:, None] + moves


class Passage(Plan):
    def __init__(self, model, device, rule, info=None):
        super().__init__(model, device, rule, info)
        self.params = draws(rule.approach).to(device) if rule.approach else None

    def bank(self, x, g, m, view, base, prior):
        cfg = self.rule
        total = base[:, None].sum(-2, keepdim=True)
        initial = self.candidates(x, g, m, view, base)
        if self.params is not None:
            u = approaches(view, base, self.params)
            added = u.clamp(-1, 1) if cfg.free else project(u, total)
            initial = torch.cat((initial, added), 1)
        if cfg.reuse and prior is not None and prior.shape == base.shape:
            # Spend one proposal slot on the previously selected suffix.
            carry = project(prior[:, None], total)
            initial = torch.cat((initial[:, :1], carry, initial[:, 2:]), 1)
        return initial

    def score(self, x, g, h, m, view, base, bank):
        cfg = self.rule
        difference = (bank - base[:, None]).square().mean((-2, -1))
        influence = 1 - (1 - cfg.local_bias) * view.active[:, None]
        cost = cfg.drift * influence * difference + 0.001 * bank.square().mean((-2, -1))
        if cfg.image:
            visual = evaluate_paths(self.net, self.cost_rule, x, g, m, bank)
            # The inherited visual scorer uses the first proposal as a prior.
            # Compare both rounds against the same inverse-model command.
            ref = (bank - bank[:, :1]).square().mean((-2, -1))
            cost = cost + cfg.image * influence * (visual + 0.03 * (difference - ref))
        if cfg.effect:
            future = self.lens.forecast(view, h, bank)
            effect = self.lens.cost(view, future)
            turn = (future[..., 4:6] - view.goal[:, None, 4:6]).square().sum(-1)
            effect = effect + (cfg.keep_angle - 1) * view.turn[:, None] * turn
            if cfg.robust:
                effort = bank.diff(dim=-2).square().mean((-2, -1))
                effect = effect + cfg.robust * effort
            cost = cost + cfg.effect * view.active[:, None] * effect
        return cost

    def decide(self, x, g, h, m, view, elapsed, prior, previous):
        cfg = self.rule
        count = cfg.horizons[(elapsed // self.step) % len(cfg.horizons)]
        base, _ = self.net.path(x, g, m, count)
        base = self.net.correct(x, m, base, g, cfg.projection)
        if elapsed < cfg.earliest:
            return base
        measured = x[:, : h.shape[-1]] - previous[:, : h.shape[-1]]
        base = lead(x, m, base, view.active, self.net, cfg, elapsed)
        base = sustain(base, h, cfg, elapsed, measured, view.active)
        if cfg.correct:
            base = self.lens.adjust(view, h, base, cfg.correct)
        bank = self.bank(x, g, m, view, base, prior)
        values = self.score(x, g, h, m, view, base, bank)
        if cfg.again:
            elite = gather(bank, values.argsort(dim=1, stable=True)[:, :4])
            noise = self.later[count]
            proposal = (elite[:, :, None] + noise[None, None]).flatten(1, 2)
            extra = project(proposal, base[:, None].sum(-2, keepdim=True))
            more = self.score(x, g, h, m, view, base, extra)
            bank = torch.cat((bank, extra), 1)
            values = torch.cat((values, more), 1)
        top = select(bank, values, cfg.margin)
        if cfg.fade:
            top = torch.lerp(base, top, view.active[:, None, None])
        return rescue(view, top, elapsed) if cfg.rescue else top

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        n = len(obs.current)
        if n < 1 or n != len(obs.goal) or len(memory) != n or n != len(obs.history):
            raise ValueError("Batch alignment")
        stamps = {0 if entry is None else entry[0] for entry in memory}
        if len(stamps) != 1:
            raise ValueError("Synchronous decisions only")
        t = stamps.pop()
        if t < 0 or bool(t) != obs.replan or t % self.step:
            raise ValueError("Clock or reset")
        rgb, desired, h = [
            torch.as_tensor(v, device=self.device)
            for v in (images(obs.current), images(obs.goal), history(obs.history))
        ]
        view = self.lens.read(rgb, desired)
        x, g = self.net.obs(torch.cat((rgb, desired))).chunk(2)
        previous = torch.stack([entry[1] for entry in memory]) if t else x
        suffix = torch.stack([entry[2] for entry in memory]) if t else None
        mask = torch.full_like(x[:, :1], float(t > 0 and self.rule.memory))
        m = self.net.observe(x, previous, h, mask)
        plan = self.decide(x, g, h, m, view, t, suffix, previous)
        state = [
            (t + self.step, v.clone(), u[self.step :].clone()) for v, u in zip(x, plan, strict=True)
        ]
        return controls(plan, obs.history.shape[-1], n), state
