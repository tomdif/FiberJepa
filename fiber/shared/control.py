"""A single feedback policy for any RGB pair and up to five control axes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .interface import controls, history, images, sha256
from .model import BLOCK, D, split
from .one import HORIZON, FiberOne
from .planner import FAST, Rule, alternatives, basis, expand


@dataclass(frozen=True)
class Settings(Rule):
    """Settings are constant for a rollout and are shared by all tasks."""

    pairs: int = 0
    iterations: int = 4
    geometry: float = 0.0
    discount: float = 0.0
    margin: float = 0.0
    start_at: int = 0
    minimum: int = 1
    code: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if self.pairs < 0 or self.iterations < 1 or not 1 <= self.minimum <= 5:
            raise ValueError("Invalid path distribution")
        if not (0.0 <= self.margin < 1.0 and 0 <= self.start_at < 50):
            raise ValueError("Invalid decision threshold")
        if min(self.geometry, self.pressure, self.code, self.discount, self.patience) < 0:
            raise ValueError("Negative cost")
        if self.flat and (self.pairs or self.bends):
            raise ValueError("All paths would be identical after flattening")


# A row is always scored on every task. All searches except 'wide' have
# the direct proposal and forty alternatives. No goal library at test time.
OPTIONS = {
    "base": Settings(),
    "blind": Settings(remember=False),
    "open": Settings(horizons=(5, 5), remember=False, span=25),
    "straight": Settings(flat=True),
    "smooth": Settings(bends=20),
    "flow": Settings(pairs=20),
    "shape": Settings(pairs=20, geometry=10),
    "spatial": Settings(bends=20, geometry=10),
    "mixed": Settings(pairs=10, bends=10, geometry=10),
    "guard": Settings(pairs=20, geometry=10, margin=0.1, minimum=2),
    "reserve": Settings(pairs=20, geometry=10, start_at=25),
    "fast": Settings(horizons=FAST, pairs=20, geometry=10),
    "wide": Settings(pairs=64, geometry=10),
}


def samples(pairs, device):
    """Fixed antithetic directions. Independent of batch order or stream count."""
    generator = torch.Generator().manual_seed(714667)
    noise = torch.randn((pairs, HORIZON, D), generator=generator)
    return torch.cat([noise, -noise], dim=0).to(device)


def evaluate_paths(net, settings, x, goal, m, bank):
    """Score consequences under the shared dynamics and a path regularizer."""
    n = bank.size(1)
    z, target, memory = (expand(t, n) for t in (x, goal, m))
    path = []
    for u in bank.split(BLOCK, dim=-2):
        z, memory = net.advance(z, memory, u)
        path.append(net.energy(z, target))
    c, code = split(z - target)
    loss = c.square().sum(-1) + settings.code * code.square().mean(-1)
    if settings.geometry:
        delta = net.features(z) - net.features(goal)[:, None]
        loss = loss + settings.geometry * delta.square().mean(-1)
    if settings.patience:
        loss = loss + settings.patience * torch.stack(path).mean(0)
    if settings.pressure:
        extra = net.target(z, target, memory, torch.ones_like(z[..., :1]))
        loss = loss + settings.pressure * extra.square().sum(-1)
    change = (bank - bank[:, :1]).square().mean((-2, -1))
    cost = 0.03 * change + 0.001 * bank.square().mean((-2, -1))
    return loss + (1 + settings.discount) * cost


def select(bank, scores, margin):
    """Leave the direct plan in place unless another improves its expected cost."""
    value, choice = scores.min(1)
    index = torch.where(value < (1 - margin) * scores[:, 0], choice, 0)
    return bank[torch.arange(len(bank), device=bank.device), index]


class OnePolicy:
    def __init__(self, model, device, rule, meta=None):
        self.net = model.to(device).eval()
        self.rule = rule
        self.device = device
        self.step = rule.span
        self.noise = samples(rule.pairs, device)
        self.bends = {
            n: basis(n * BLOCK, rule.bends, device) * rule.strength
            for n in set(rule.horizons)
            if rule.bends
        }
        self.meta = dict(
            model="FiberOne",
            device=str(device),
            commit=self.step,
            parameters=sum(p.numel() for p in model.parameters()),
            rule={**asdict(rule), "horizons": list(rule.horizons)},
            **(meta or {}),
        )

    def candidates(self, x, goal, m, base):
        r = self.rule
        n = base.shape[1] // BLOCK
        bank = alternatives(base, self.bends[n]) if r.bends else base[:, None]
        if r.pairs:
            u = self.net.flow.routes(x, goal, m, base, self.noise, r.iterations)
            bank = torch.cat([bank, u], dim=1)
        return bank

    def predict(self, x, goal, previous, recent, elapsed):
        r = self.rule
        n = r.horizons[(elapsed // self.step) % len(r.horizons)]
        seen = float(elapsed > 0 and r.remember)
        m = self.net.observe(x, previous, recent, torch.full_like(x[:, :1], seen))
        base, _ = self.net.path(x, goal, m, n)
        base = self.net.correct(x, m, base, goal, r.projection)
        if r.flat:
            return base.mean(-2, keepdim=True).expand_as(base)
        if n < r.minimum or elapsed < r.start_at or not (r.pairs or r.bends):
            return base
        bank = self.candidates(x, goal, m, base)
        scores = evaluate_paths(self.net, r, x, goal, m, bank)
        return select(bank, scores, r.margin)

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        n = len(obs.current)
        if not n or len(obs.goal) != n or len(obs.history) != n or len(memory) != n:
            raise ValueError("Batch alignment")
        times = {0 if m is None else m[0] for m in memory}
        if len(times) != 1:
            raise ValueError("Expected synchronous decisions")
        elapsed = times.pop()
        if bool(elapsed) != bool(obs.replan) or elapsed < 0 or elapsed % self.step:
            raise ValueError("Inconsistent elapsed time")
        x, g, h = [
            torch.as_tensor(a, device=self.device)
            for a in (images(obs.current), images(obs.goal), history(obs.history))
        ]
        z, goal = self.net.obs(torch.cat((x, g))).chunk(2)
        previous = torch.stack([m[1] for m in memory]) if elapsed else z
        plan = self.predict(z, goal, previous, h, elapsed)
        out = controls(plan, obs.history.shape[-1], n)
        return out, [(elapsed + self.step, v.clone()) for v in z]


def load_weights(path, *, smoke=False):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["config"] != {"architecture": "FiberOne"} or ck["steps"] != ck["step"] + 1:
        raise ValueError("Expected a complete FiberOne fit")
    if not smoke and ck["small"] is not None:
        raise ValueError("Smoke-test fit")
    net = FiberOne(ck["model"]["obs.regions.colors"])
    net.load_state_dict(ck["model"], strict=True)
    if sum(x.numel() for x in net.parameters()) != ck["parameters"]:
        raise ValueError("Architecture changed")
    info = dict(
        ckpt=sha256(path),
        seed=ck["seed"],
        parent=ck["parent_seed"],
        variant=ck["variant"],
        updates=ck["step"] + 1,
        pretrained=ck["parent_sha256"],
    )
    return net, info


def make(path, device, setting, *, smoke=False):
    rule = OPTIONS[setting] if isinstance(setting, str) else setting
    net, info = load_weights(path, smoke=smoke)
    return OnePolicy(net, device, rule, info)
