"""Replan from visual feedback with one clock and a fixed search rule.

The inner controller never receives a task, simulator, actuator mask, reward,
episode identifier, success bit or source of demonstrations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import pi

import torch

from .interface import controls, history, images, sha256
from .model import BLOCK, D, SharedFiber


@dataclass(frozen=True)
class Rule:
    horizons: tuple[int, ...] = (5, 4, 3, 2, 1, 5, 4, 3, 2, 1)
    projection: int = 0
    remember: bool = True
    span: int = BLOCK
    bends: int = 0
    strength: float = 1.0
    pressure: float = 0.0
    patience: float = 0.0
    flat: bool = False

    def __post_init__(self):
        if self.span not in (5, 25) or len(self.horizons) * self.span != 50:
            raise ValueError("Use the 50-command evaluation schedule")
        if min(self.horizons) * BLOCK < self.span or max(self.horizons) > 5:
            raise ValueError("Insufficient or untrained horizon")
        if self.bends < 0 or self.projection < 0 or (self.remember and self.span != BLOCK):
            raise ValueError("History must cover the last decision")


FAST = (3, 2, 1, 2, 1) * 2
GUIDE = Rule(projection=2)
RULES = {
    "open": Rule(horizons=(5, 5), projection=2, remember=False, span=25),
    "plain": Rule(remember=False),
    "recent": Rule(),
    "guide": GUIDE,
    "short": Rule(horizons=FAST),
    "correct": Rule(horizons=FAST, projection=2),
    "paths": Rule(bends=20),
    "rank": Rule(bends=20, pressure=0.5),
    "combine": Rule(bends=20, pressure=0.5, projection=2),
    "rapid": Rule(horizons=FAST, bends=20, pressure=0.5),
}


def project(trial, total):
    """Closest bounded command sequence with the requested sum per coordinate."""
    # A constant shift per axis enforces the sum. Clipping alone can change
    # the endpoint. Start with a bracket wide enough for any finite input.
    lo = -1.0 - trial.amax(-2, keepdim=True)
    hi = 1.0 - trial.amin(-2, keepdim=True)
    for _ in range(22):
        mid = (lo + hi) * 0.5
        increase = (trial + mid).clamp(-1, 1).sum(-2, keepdim=True) < total
        lo, hi = torch.where(increase, mid, lo), torch.where(increase, hi, mid)
    return (trial + (lo + hi) * 0.5).clamp(-1, 1)


def basis(n, pairs, device):
    """Opposite, smooth bends in actuator space with deterministic amplitude."""
    rng = torch.Generator().manual_seed(8013659)
    t = (torch.arange(n, dtype=torch.float32) + 0.5) * (pi / n)
    freq = torch.arange(1, 4, dtype=t.dtype)
    waves = torch.cos(freq[:, None] * t)
    weights = torch.randn((pairs, D, 3), generator=rng) / freq
    angles = (weights @ waves).transpose(1, 2)
    peak = angles.abs().amax((-1, -2), keepdim=True).clamp_min(1e-6)
    scale = torch.tensor([0.06, 0.13, 0.25, 0.4])[torch.arange(pairs) % 4]
    bend = angles * (scale[:, None, None] / peak)
    return torch.cat((bend, -bend), 0).to(device)


def alternatives(plan, perturb, flat=False):
    """Keep the proposal itself exact and include alternatives on its fiber."""
    original = plan[:, None]
    summed = original.sum(dim=-2, keepdim=True)
    candidates = project(original + perturb[None], summed)
    if flat:
        candidates = candidates.mean(-2, keepdim=True).expand_as(candidates)
        original = original.mean(-2, keepdim=True).expand_as(original)
    return torch.cat((original, candidates), 1)


def expand(x, n):
    return x[:, None].expand(-1, n, -1)


def choose(net, rule, x, goal, memory, bank):
    """Select one path using latent outcome, estimated control still needed and effort."""
    n = bank.size(1)
    current, target, m = (expand(v, n) for v in (x, goal, memory))
    v, context = current, m
    distance = []
    for u in bank.split(BLOCK, dim=-2):
        v, context = net.advance(v, context, u)
        distance.append(net.energy(v, target))
    score = distance[-1]
    if rule.patience:
        score = score + rule.patience * torch.stack(distance).mean(0)
    if rule.pressure:
        remaining = net.target(v, target, context, torch.ones_like(v[..., :1]))
        score = score + rule.pressure * remaining.square().sum(-1)
    drift = (bank - bank[:, :1]).square().mean((-2, -1))
    score = score + 0.03 * drift + 0.001 * bank.square().mean((-2, -1))
    index = score.argmin(1)
    return bank[torch.arange(len(bank), device=bank.device), index]


class Policy:
    """Image-only policy with per-stream memory of one prior observation."""

    def __init__(self, model, device, rule, meta=None):
        self.net = model.to(device).eval()
        self.rule = rule
        self.device = device
        self.step = rule.span
        self.noise = {
            n: basis(n * BLOCK, rule.bends, device) for n in set(rule.horizons) if rule.bends
        }
        self.meta = dict(
            model="SharedFiber",
            device=str(device),
            commit=rule.span,
            rule={**asdict(rule), "horizons": list(rule.horizons)},
            parameters=sum(p.numel() for p in model.parameters()),
            **(meta or {}),
        )

    def predict(self, x, goal, prev, recent, elapsed):
        n = self.rule.horizons[elapsed // self.step]
        known = float(elapsed > 0 and self.rule.remember)
        memory = self.net.observe(x, prev, recent, torch.full_like(x[..., :1], known))
        path, _ = self.net.path(x, goal, memory, n)
        u = self.net.correct(x, memory, path, goal, self.rule.projection)
        if self.rule.bends:
            bank = alternatives(u, self.noise[n] * self.rule.strength, self.rule.flat)
            u = choose(self.net, self.rule, x, goal, memory, bank)
        return u

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        n = len(obs.current)
        if not n or len(obs.goal) != n or len(obs.history) != n or len(memory) != n:
            raise ValueError("Batch alignment")
        times = {0 if m is None else m[0] for m in memory}
        if len(times) != 1:
            raise ValueError("Batch only synchronous decisions")
        time = times.pop()
        if bool(time) != bool(obs.replan) or not 0 <= time < 50 or time % self.step:
            raise ValueError("Inconsistent reset or elapsed time")
        rgb, target, h = [
            torch.as_tensor(a, device=self.device)
            for a in (images(obs.current), images(obs.goal), history(obs.history))
        ]
        x, goal = self.net.obs(torch.cat((rgb, target))).chunk(2)
        previous = torch.stack([p[1] for p in memory]) if time else x
        plan = self.predict(x, goal, previous, h, time)
        moves = controls(plan, obs.history.shape[-1], n)
        return moves, [(time + self.step, v.clone()) for v in x]


def make(path, device, setting, smoke=False):
    rule = RULES[setting] if isinstance(setting, str) else setting
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not smoke and (ck["small"] is not None or ck["steps"] != ck["step"] + 1):
        raise ValueError("Use a completed fit")
    net = SharedFiber()
    net.load_state_dict(ck["model"], strict=True)
    info = dict(
        ckpt=sha256(path),
        seed=ck["seed"],
        variant=ck["variant"],
        updates=ck["step"] + 1,
    )
    policy = Policy(net, device, rule, info)
    if policy.meta["parameters"] != ck["parameters"]:
        raise ValueError("Architecture changed")
    return policy
