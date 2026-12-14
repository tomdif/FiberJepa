"""Decide which parts of an unobserved hand motion belong to the selected object."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import torch

from fiberjepa import attachment, coupling

from . import coupling_fit as fit
from . import protocol as p
from . import seams, visual

RULES = ("still", "intent", "checked", *fit.MODES)


def file(mode, seed):
    prefix = fit.name(mode, seed)
    path = fit.MODEL / (prefix + ".pt")
    log = fit.LOG / (prefix + ".json")
    return path, log


@lru_cache
def predictor(mode, seed=0):
    path, log = file(mode, seed)
    card = json.loads(log.read_text())
    net, info = attachment.load(path, sha256=card["digest"])
    p.check(
        all(card[k] == v for k, v in info.items())
        and info["seed"] == seed
        and info["mode"] == mode
        and info["module"] == p.digest(coupling.__file__)
        and info["code"] == p.digest(fit.__file__)
        and info["steps"] == fit.UPDATES,
        "Changed fit",
    )
    return net


@torch.inference_mode()
def transfer(mode, start, history, seed=0):
    if mode not in fit.MODES:
        raise ValueError("Unknown measurement choice")
    x = torch.as_tensor(start[None], dtype=torch.float32)
    path = coupling.wrist(torch.as_tensor(history[None], dtype=torch.float32))
    obs = fit.inputs(path, mode)
    y = predictor(mode, seed)(x, obs, torch.tensor([len(history)]))
    return y.pose[0].numpy().astype(np.float64)


def predict(rule, start, history, destination, failed):
    """The learned arm receives neither the destination nor the failure flag."""
    if rule == "still" or (rule == "checked" and failed):
        return start.copy()
    if rule in ("intent", "checked"):
        return destination.copy()
    return transfer(rule, start, history)


def update(images, n, memory, j, proposal):
    """Every optical measurement, including a support assignment, has priority."""
    if images.any():
        x = seams.measure(images, n, memory)
    else:
        p.check(memory is not None, "Missing initial frame")
        x = memory.copy()
        x[:, 4] = 0
    if memory is not None and x[j, 4] == 0:
        x[j, :4] = proposal
    return x


def intention(ctrl):
    # A square has four equivalent yaw coordinates.
    angle = ctrl.yaw[ctrl.block] + ctrl.exit_angle - ctrl.turn
    return np.r_[ctrl.to, angle]


class Observer(visual.Visual):
    """Run the released planner with one additional estimate at each re-observation."""

    def __init__(self, n, goal, rule):
        p.check(rule in RULES, "Wrong update")
        super().__init__(n, seams.cut(goal, n))
        self.rule = rule
        self.path = []
        self.intent = []
        self.priors = []
        self.miss_count = []

    def __call__(self, arm, images=None):
        p.check(self.observe() == (images is not None), "Unexpected image")
        self.path.append(arm.copy())
        if images is not None:
            c = self.actor.ctrl
            j = int(c.block) if self.intent else None
            count = int(c.grasp_misses)
            if self.intent:
                prior = predict(
                    self.rule,
                    self.memory[j, :4],
                    np.stack(self.path),
                    self.intent[-1],
                    count > self.miss_count[-1],
                )
            else:
                prior = np.zeros(4)
            self.memory = update(images, self.n, self.memory, j, prior)
            self.path = [arm.copy()]
            self.priors.append(prior)
            self.miss_count.append(count)
        result = self.actor(visual.state(arm, self.memory), self.goal)
        if images is not None:
            self.intent.append(intention(self.actor.ctrl))
        return result
