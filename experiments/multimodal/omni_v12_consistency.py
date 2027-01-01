"""Estimate an unknown shared actuator convention after three ordinary episodes.

The warm-up policy pursues its provided goal. Two trajectories identify
a transform, and a third must corroborate it on entirely new images and
actions. No outcome, reward, task, environment state or hidden mapping is
an input. The selector is frozen for subsequent episodes of the session.
"""

import torch

from . import omni_v12_alignment as basis
from . import omni_v12_passive as model


def improvements(e):
    # per-step twin comparison, averaged within an episode
    return ((e[:, :1] - e) / e[:, :1].clamp_min(1.0e-6)).clamp(-1, 1).mean(0)


def nominate(bank, train):
    assert len(train) == 2
    relative = torch.stack([improvements(x) for x in train])
    score = relative.mean(0).amin(-1)
    index = int(score.argmax())
    weights = (score * 15.0).softmax(0)
    smooth = basis.polar((bank * weights[:, None, None]).sum(0) + 0.02 * bank[0])
    return torch.stack([bank[0], bank[index], smooth]), index


def accept(errors):
    assert len(errors) == 3
    scores = torch.stack([improvements(x) for x in errors])
    # Only the first two trajectories may rank alternatives. The final
    # trajectory can veto a change but cannot choose one.
    train = scores[:2].mean(0).amin(-1)
    which = 2 if train[2] > train[1] + 0.025 else 1
    val = scores[:, which].amin(-1)
    # Each episode must independently cut the less favorable predictor's
    # mean normalized error by at least one quarter. Screen locked before
    # evaluating the next set of simulated actuator transformations.
    yes = bool(val.min() > 0.25)
    return which if yes else 0, dict(proposed=which, margins=val.tolist(), gain=float(train[which]))


@torch.inference_mode()
def infer(net, sequences, d):
    assert len(sequences) == 3
    bank = model.catalogue(d)
    n = [len(s) for s in sequences]
    if min(n) < 2:
        return bank[0], dict(samples=n, choice=0, reason="insufficient")

    def collect(v, candidates):
        maps = candidates.to(v[0][0].device)
        return torch.stack([model.errors(net, *row, maps) for row in v])

    screen = [collect(v, bank) for v in sequences[:2]]
    choices, at = nominate(bank, screen)
    errors = [collect(v, choices) for v in sequences]
    pick, info = accept(errors)
    return choices[pick], dict(
        samples=n,
        choice=pick,
        at=at,
        gate=info,
        screen=[x.tolist() for x in screen],
        candidates=choices.tolist(),
        errors=[x.tolist() for x in errors],
    )


class Record:
    """Save one transition only when the next real observation arrives."""

    def __init__(self, net, ssl):
        self.actor = model.search.Planner(net, ssl, "open")
        self.history = []

    @torch.inference_mode()
    def plan(self, current, goal, d):
        v = self.actor.plan(current, goal, d)
        z = self.actor.previous
        if hasattr(self, "prev"):
            self.history.append((self.prev, self.z, z, self.last))
            self.prev = self.z
        else:
            self.prev = z
        self.z = z
        self.last = self.actor.last[0, :, :d]
        return v
