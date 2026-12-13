"""Score when an interaction is completed and what happens during the return.

Every candidate retains the original bounded endpoint constraint. The local
model already predicts a trajectory. This scorer uses its intermediate states
to evaluate placement, late changes and the chance of leaving the camera.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MethodType

import torch

from .shared.control import evaluate_paths
from .shared.interaction import response
from .shared.passage import Passage


@dataclass(frozen=True)
class Preference:
    lead: float = 0.0
    settle: float = 0.0
    window: float = 0.2
    border: float = 0.0
    anytime: float = 0.0
    first: int = 0

    def __post_init__(self):
        if (
            min(self.lead, self.settle, self.border, self.first) < 0
            or not (0 < self.window <= 0.6 and 0 <= self.anytime <= 1)
            or self.first % 5
        ):
            raise ValueError("Invalid stage preference")


TRIALS = {
    "original": Preference(),
    "early": Preference(lead=0.25),
    "earlier": Preference(lead=1),
    "half": Preference(lead=0.3, window=0.5),
    "stay": Preference(settle=1),
    "quiet": Preference(settle=0.2),
    "frame": Preference(border=2),
    "wide": Preference(border=10),
    "stop": Preference(anytime=0.6),
    "touch": Preference(anytime=1),
    "place": Preference(lead=0.25, settle=0.2, border=2),
    "return": Preference(lead=1, settle=1, border=10),
    "balance": Preference(0.25, 0.2, 0.2, 2, 0.5),
    "retry": Preference(0.25, 0.2, 0.2, 2, 0.5, 25),
    "edge_retry": Preference(border=10, first=25),
    "hold_retry": Preference(lead=0.5, settle=0.5, first=25),
}


def predicted(model, view, h, bank):
    n = bank.shape[1]
    state = view.state[:, None].expand(-1, n, -1)
    context = view.context[:, None].expand(-1, n, -1)
    positions = response(state, h[:, None].expand(-1, n, -1, -1), bank, view.kernel[:, None])
    trail = []
    carry = torch.zeros_like(state[..., :3])
    for p in positions.unbind(-2):
        state, carry, _ = model.step(state, context, p, carry)
        trail.append(state)
    return torch.stack(trail, -2)


def cost(view, trail, angle, spec):
    """Compare predicted poses in image units at identical instants."""
    scale = view.context[:, None, :1].clamp(0.07, 0.5)
    weight = angle * view.turn[:, None, None]
    d = trail - view.goal[:, None, None, :]
    wrist, other, rotation = d.chunk(3, -1)
    finger = 0.45 * wrist.square().sum(-1) / scale.square()
    placed = other.square().sum(-1) / scale.square() + weight * rotation.square().sum(-1)
    score = (placed + finger)[..., -1]
    if spec.anytime:
        score = torch.lerp(score, (placed + finger).amin(-1), spec.anytime)
    # A final short correction may need every remaining action to make contact.
    if trail.size(-2) > 5:
        n = round(spec.window * trail.size(-2))
        if spec.lead:
            score = score + spec.lead * placed[..., -n - 1 : -1].mean(-1)
        if spec.settle:
            # A small terminal error achieved by a fast crossing is fragile.
            change = trail[..., -n - 1 : -1, 2:] - trail[..., -1:, 2:]
            motion = change[..., :2].square().sum(-1) / scale.square() + weight * change[
                ..., 2:
            ].square().sum(-1)
            score = score + spec.settle * motion.mean(-1)
    if spec.border:
        excess = (trail[..., :2].abs() - 0.95).relu().amax(-1)
        score = score + spec.border * (excess / scale).square().amax(-1)
    return score


def score(self, x, g, h, m, view, base, bank):
    cfg = self.rule
    difference = (bank - base[:, None]).square().mean((-2, -1))
    influence = 1 - (1 - cfg.local_bias) * view.active[:, None]
    prior = cfg.drift * influence * difference + 0.001 * bank.square().mean((-2, -1))
    visual = evaluate_paths(self.net, self.cost_rule, x, g, m, bank)
    ref = (bank - bank[:, :1]).square().mean((-2, -1))
    prior = prior + cfg.image * influence * (visual + 0.03 * (difference - ref))
    trail = predicted(self.lens.local, view, h, bank)
    effect = cost(view, trail, cfg.keep_angle, self.preference)
    return prior + cfg.effect * view.active[:, None] * effect


def install(who, name):
    """Apply a fixed preference to an unmodified eager Unified or Ten instance."""
    if name == "original":
        return who
    actor = getattr(who, "actor", who)
    if "score" in vars(actor) or actor.rule.robust or actor.meta.get("forecasts") != 641:
        raise ValueError("Expected the original 641-candidate planner")
    spec = TRIALS[name]
    actor.preference = spec
    if not spec.first:
        actor.score = MethodType(score, actor)
    else:
        # A serial controller receives synchronous batches. Restore the
        # previous function on all exits, even if a planning call fails.
        decide = actor.decide

        def control(self, x, g, h, m, view, elapsed, prior, previous, guide=None):
            fn = score if elapsed >= spec.first else Passage.score
            self.score = MethodType(fn, self)
            try:
                return decide(x, g, h, m, view, elapsed, prior, previous, guide)
            finally:
                del self.score

        actor.decide = MethodType(control, actor)
    who.meta.update(placement=asdict(spec))
    return who
