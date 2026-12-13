"""One common visual history and one ranking rule, independent of the simulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .control import Settings, evaluate_paths, samples, select
from .interface import controls, history, images, sha256
from .lens import Lens, detours, lattice
from .model import BLOCK, SharedFiber
from .one import FiberOne
from .planner import basis, project


class Tracker(nn.Module):
    """One image model with global and local visual forecasts."""

    def __init__(self, colors, *, flow=True):
        super().__init__()
        self.backbone = FiberOne(colors) if flow else SharedFiber()
        self.lens = Lens(colors)


@dataclass(frozen=True)
class Strategy:
    bends: int = 20
    shapes: int = 0
    via: int = 0
    again: int = 0
    projection: int = 0
    strength: float = 1.0
    effect: float = 1.0
    image: float = 0.15
    drift: float = 1.0
    correct: float = 0.0
    margin: float = 0.0
    rescue: bool = False
    memory: bool = True
    fade: bool = True
    earliest: int = 0
    horizons: tuple[int, ...] = (5, 4, 3, 2, 1)
    span: int = 5

    def __post_init__(self):
        if min(self.bends, self.shapes, self.via, self.again, self.earliest, self.projection) < 0:
            raise ValueError("Invalid search settings")
        if self.again and self.size() < 4:
            raise ValueError("Need four first round choices")
        if not self.horizons or min(self.horizons) < 1 or max(self.horizons) > 5:
            raise ValueError("Horizon")
        if self.span not in (BLOCK, 25) or min(self.horizons) * BLOCK < self.span:
            raise ValueError("Commitment")
        if self.span != BLOCK and self.rescue:
            raise ValueError("Visibility check expects five-command updates")
        if min(self.effect, self.image, self.strength, self.drift, self.correct, self.margin) < 0:
            raise ValueError("Negative penalty")

    def size(self):
        return 1 + 2 * (self.bends + self.shapes) + self.via

    def total(self):
        return self.size() + self.again * 8


PROBES = {
    "untouched": Strategy(bends=0, correct=0),
    "ranked": Strategy(image=0.0),
    "joint": Strategy(),
    "guided": Strategy(correct=1.0, rescue=True),
    "contact": Strategy(bends=24, via=80, correct=1.0, rescue=True),
    "second": Strategy(bends=24, via=80, again=12, correct=1.0, rescue=True),
    "smooth": Strategy(bends=64, again=12, correct=1.0, rescue=True),
    "recover": Strategy(bends=24, via=80, again=12, correct=1.0, rescue=True, earliest=25),
    "draw": Strategy(bends=8, shapes=16, via=80, again=12, correct=1.0, rescue=True),
    "flow": Strategy(bends=24, shapes=40, again=12, correct=1.0, rescue=True),
}


def gather(bank, which):
    order = which[..., None, None].expand(-1, -1, bank.size(2), bank.size(3))
    return torch.gather(bank, 1, order)


def rescue(view, plan, elapsed):
    """A missing controlled region can lie outside the camera.

    Try moving inward from the two edges nearest the visible target. Later
    probes undo those offsets and try the other edges. A new visible marker
    immediately returns control to the normal feedback rule.
    """
    goal = view.goal[..., :2]
    missing = (view.mass[:, 0, 0] <= 1.5) & (view.mass[:, 1, 0] > 1.5)
    other = view.mass[:, :, 1].amin(1) > 1.5
    axis = torch.where(
        goal.abs().argmax(-1)[:, None] == torch.arange(2, device=goal.device), 1.0, 0.0
    )
    direction = torch.where(goal >= 0, -1.0, 1.0)
    first = direction * axis
    second = direction * (1 - axis)
    offsets = (first, second, -2 * first, -2 * second, first + second)
    probe = offsets[(elapsed // BLOCK) % len(offsets)]
    command = (0.58 * probe[:, None] @ view.back / BLOCK).clamp(-1, 1)
    use = (missing & other)[:, None, None]
    return torch.where(
        use, torch.lerp(plan, command.expand_as(plan), view.goal_trust[:, None, None]), plan
    )


class Plan:
    def __init__(self, model, device, rule, info=None):
        self.model = model.to(device).eval()
        self.rule = rule
        self.device = device
        self.step = rule.span
        self.net = model.backbone
        self.lens = model.lens
        self.cost_rule = Settings()
        if rule.shapes and not isinstance(self.net, FiberOne):
            raise ValueError("This fit has no flow module")
        self.noise = samples(rule.shapes, device)
        self.via = lattice(rule.via).to(device) if rule.via else None
        self.initial = {
            n: basis(n * BLOCK, rule.bends, device) * rule.strength
            for n in set(rule.horizons)
            if rule.bends
        }
        self.later = {
            n: basis(n * BLOCK, rule.again, device) * 0.45 for n in set(rule.horizons) if rule.again
        }
        self.meta = dict(
            model="FiberOne tracker",
            parameters=sum(p.numel() for p in self.model.parameters()),
            device=str(device),
            commit=self.step,
            forecasts=rule.total(),
            rule={**asdict(rule), "horizons": list(rule.horizons)},
            **(info or {}),
        )

    def candidates(self, x, g, m, view, base):
        k = base.shape[1] // BLOCK
        total = base[:, None].sum(-2, keepdim=True)
        original = base[:, None]
        bank = [original]
        variants = []
        if self.rule.bends:
            variants.append(original + self.initial[k][None])
        if self.rule.via:
            variants.append(detours(view, base, self.via))
        if variants:
            bank.append(project(torch.cat(variants, 1), total))
        if self.rule.shapes:
            bank.append(self.net.flow.routes(x, g, m, base, self.noise))
        return torch.cat(bank, 1)

    def score(self, x, g, h, m, view, base, bank):
        cfg = self.rule
        difference = (bank - base[:, None]).square().mean((-2, -1))
        cost = cfg.drift * difference + 0.001 * bank.square().mean((-2, -1))
        if cfg.effect:
            future = self.lens.forecast(view, h, bank)
            effect = self.lens.cost(view, future)
            cost = cost + cfg.effect * view.active[:, None] * effect
        if cfg.image:
            visual = evaluate_paths(self.net, self.cost_rule, x, g, m, bank)
            cost = cost + cfg.image * visual
        return cost

    def choose(self, x, g, h, m, view, base):
        cfg = self.rule
        bank = self.candidates(x, g, m, view, base)
        values = self.score(x, g, h, m, view, base, bank)
        if cfg.again:
            # Re-score only the new candidates. Keep all earlier predictions.
            keep = values.argsort(dim=1, stable=True)[:, :4]
            elite = gather(bank, keep)
            noise = self.later[base.shape[1] // BLOCK]
            proposal = (elite[:, :, None] + noise[None, None]).flatten(1, 2)
            extra = project(proposal, base[:, None].sum(-2, keepdim=True))
            added = self.score(x, g, h, m, view, base, extra)
            bank = torch.cat((bank, extra), 1)
            values = torch.cat((values, added), 1)
        top = select(bank, values, cfg.margin)
        if cfg.fade:
            # A convex interpolation stays on the same bounded fiber.
            top = base + view.active[:, None, None] * (top - base)
        return top

    def predict(self, x, goal, h, previous, view, elapsed):
        cfg = self.rule
        count = cfg.horizons[(elapsed // self.step) % len(cfg.horizons)]
        seen = elapsed > 0 and cfg.memory and self.step == BLOCK
        m = self.net.observe(x, previous, h, torch.full_like(x[:, :1], float(seen)))
        base, _ = self.net.path(x, goal, m, count)
        base = self.net.correct(x, m, base, goal, cfg.projection)
        if elapsed < cfg.earliest:
            return base
        if cfg.correct:
            base = self.lens.adjust(view, h, base, cfg.correct)
        plan = self.choose(x, goal, h, m, view, base) if cfg.size() > 1 else base
        return rescue(view, plan, elapsed) if cfg.rescue else plan

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        n = len(obs.current)
        if not n or len(obs.goal) != n or len(obs.history) != n or len(memory) != n:
            raise ValueError("Batch alignment")
        times = {0 if k is None else k[0] for k in memory}
        if len(times) != 1:
            raise ValueError("Synchronous decisions only")
        t = times.pop()
        if t < 0 or bool(t) != obs.replan or t % self.step:
            raise ValueError("Invalid reset or elapsed time")
        current, desired, past = [
            torch.as_tensor(x, device=self.device)
            for x in (images(obs.current), images(obs.goal), history(obs.history))
        ]
        view = self.lens.read(current, desired)
        x, g = self.net.obs(torch.cat((current, desired))).chunk(2)
        previous = torch.stack([k[1] for k in memory]) if t else x
        plan = self.predict(x, g, past, previous, view, t)
        return controls(plan, obs.history.shape[-1], n), [(t + self.step, v.clone()) for v in x]


def load(path):
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if packet["variant"] != "tracker" or packet["small"] or packet["step"] + 1 != packet["steps"]:
        raise ValueError("Expected a complete shared tracking checkpoint")
    values = packet["model"]
    model = Tracker(values["lens.measure.palette"], flow=packet["config"]["flow"])
    model.load_state_dict(values, strict=True)
    if sum(p.numel() for p in model.parameters()) != packet["parameters"]:
        raise ValueError("Parameter count")
    return model, dict(
        ckpt=sha256(path),
        seed=packet["seed"],
        variant=packet["variant"],
        source=packet["source"],
        updates=packet["steps"],
    )


def make(path, device, setting):
    rule = PROBES[setting] if isinstance(setting, str) else setting
    net, info = load(path)
    return Plan(net, device, rule, info)
