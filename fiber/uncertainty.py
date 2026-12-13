"""Use the last search round to check stability of 16 fixed paths.

The same eight perturbations are shared by every candidate in a scene.
Only internal estimates change. The policy executes an unperturbed plan.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product as cartesian
from types import MethodType

import torch

from .interval import Ten
from .placement import install
from .shared.control import select
from .shared.parts import product
from .shared.planner import project
from .shared.roles import unit_angle
from .shared.tracker import gather
from .spans import OPTIONS
from .unified import controller

KEEP = 16
REPEATS = 8
SIGNS = tuple(cartesian((-1.0, 1.0), repeat=3))


@dataclass(frozen=True)
class Risk:
    shift: float = 0.0
    angle: float = 0.0
    gain: float = 0.0
    mix: float = 0.5
    worst: float = 0.0

    def __post_init__(self):
        if not all(0 <= x <= 1 for x in (self.shift, self.angle, self.gain, self.mix, self.worst)):
            raise ValueError("Expected fractional changes and weights")


TRIALS = {
    "plain": None,
    "visible": None,
    "nominal": Risk(),
    "small": Risk(0.02, 0.02),
    "pose": Risk(0.06, 0.06),
    "broad": Risk(0.14, 0.14),
    "response": Risk(gain=0.02),
    "strength": Risk(gain=0.06),
    "combined": Risk(0.05, 0.05, 0.025),
    "cautious": Risk(0.05, 0.05, 0.025, worst=0.5),
    "light": Risk(0.05, 0.05, 0.025, mix=0.15),
    "average": Risk(0.05, 0.05, 0.025, mix=1),
}


def repeat(x):
    return x.repeat_interleave(REPEATS, dim=0)


def perturb(view, risk, patterns):
    """Shift the contacted region, rotate its image code and scale its response.

    Three independent signs and their interaction terms form orthogonal,
    zero-mean columns. No changes are made to the goal, weights or sensors.
    """
    n = len(view.state)
    variants = type(view)(*(repeat(v) for v in view))
    signs = patterns.repeat(n, 1)
    finger, center, rotation = variants.state.chunk(3, -1)
    scale = variants.context[:, :1].clamp(0.07, 0.5)
    center = center + signs[:, :2] * scale * risk.shift
    rotation = product(rotation, unit_angle(signs[:, 2] * risk.angle))
    state = torch.cat((finger, center, rotation), 1)
    interaction = signs[:, :2] * signs[:, 2:3]
    gain = 1 + interaction[:, None] * risk.gain
    return variants._replace(state=state, kernel=variants.kernel * gain)


def pool(original, scores, spec):
    """Combine nominal cost and the same candidates' nearby costs."""
    check = scores.mean(1)
    if spec.worst:
        check = torch.lerp(check, scores.amax(1), spec.worst)
    return torch.lerp(original, check, spec.mix)


def refine(self, x, g, h, m, view, base, bank, noise):
    cfg = self.recipe
    if noise.shape[:2] != (4, KEEP * REPEATS) or bank.shape[1] != 129:
        raise ValueError("This experiment uses a 641-forecast budget")
    scores = self.score(x, g, h, m, view, base, bank)
    total = base[:, None].sum(-2, keepdim=True)
    # Identical initial 129 scores and three rounds of 128. The chosen parents
    # are real plans from the search, including the projected action sum.
    for step in noise[:-1].unbind(0):
        chosen = scores.argsort(dim=1, stable=True)[:, : cfg.elite]
        retained = gather(bank, chosen)
        keep = scores.gather(1, chosen)
        proposals = retained[:, self.parents] + step[None]
        new = project(proposals, total)
        values = self.score(x, g, h, m, view, base, new)
        bank = torch.cat((retained, new), 1)
        scores = torch.cat((keep, values), 1)
    ids = scores.argsort(dim=1, stable=True)[:, :KEEP]
    candidates = gather(bank, ids)
    original = scores.gather(1, ids)
    near = perturb(view, self.risk, self.signs)
    checked = self.score(
        repeat(x), repeat(g), repeat(h), repeat(m), near, repeat(base), repeat(candidates)
    )
    combined = pool(original, checked.reshape(len(x), REPEATS, KEEP), self.risk)
    return select(candidates, combined, 0.0)


def build(path, device, step, choice):
    if step not in (5, 10) or choice not in TRIALS:
        raise ValueError("Unknown interval or comparison")
    who = controller(path, device) if step == 5 else Ten(path, device, OPTIONS["long25"])
    install(who, "original" if choice == "plain" else "wide")
    actor = getattr(who, "actor", who)
    spec = TRIALS[choice]
    if spec is not None:
        actor.risk = spec
        actor.signs = torch.tensor(SIGNS, dtype=torch.float32, device=device)
        actor.refine = MethodType(refine, actor)
        who.meta["uncertainty"] = dict(**asdict(spec), paths=KEEP, checks=REPEATS)
    return who
