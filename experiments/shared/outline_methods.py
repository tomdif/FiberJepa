"""Matched interventions on the joint controller, without changing global bindings.

One forward pass can use a different choice of initial proposals, projection,
or local scoring term. All remaining operations are inherited by that instance.
"""

from __future__ import annotations

from dataclasses import replace
from types import FunctionType, MethodType

import torch

from fiber import adaptation, combined, rollout, swept, unified_v2
from fiber.registration import Registered
from fiber.shared.planner import basis, project

from . import loop_bench, rollout_bench, v2_fit
from .challenge import digest
from .controls import bounded, substitution
from .transcript import check

INTERVENTIONS = ("geometric", "smooth", "clamp", "global")
METHODS = ("previous", "contact", "aligned", "raw", "v2", *INTERVENTIONS)


def alter_projection(actor, operation):
    """Privately bind every active candidate projection, including the swept curves."""
    check(
        not actor.rule.shapes and not actor.sampling.delayed and not actor.rule.free,
        "Unaccounted projection path",
    )
    targets = ["candidates", "standard_bank", "choices", "refine"]
    if hasattr(actor, "refine_bank"):
        targets.append("refine_bank")
    for key in targets:
        method = getattr(actor, key)
        setattr(actor, key, MethodType(substitution(method.__func__, operation), actor))
    # Swept proposals are made in a helper function, called by the installed bank.
    fn = actor.bank.__func__
    check(fn is swept.bank and fn.__globals__["sweep"] is swept.sweep, "Unexpected sweep")
    copied = FunctionType(
        fn.__code__,
        dict(fn.__globals__, sweep=substitution(swept.sweep, operation)),
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    actor.bank = MethodType(copied, actor)


def alternative(self, x, g, h, m, view, base, previous, cycle=None):
    """Keep the inverse trajectory, suffix reuse and all subsequent refinement."""
    if cycle is not None and self.update.reset:
        previous = None
    if self.control == "geometric":
        return self.bank(x, g, m, view, base, previous)
    perturb = self.matched[base.size(1)]
    total = base[:, None].sum(-2, keepdim=True)
    changed = project(base[:, None] + perturb[None], total)
    if self.rule.reuse and previous is not None and previous.shape == base.shape:
        carry = project(previous[:, None], total)
        changed = torch.cat((carry, changed[:, 1:]), 1)
    return torch.cat((base[:, None], changed), 1)


def intervene(policy, method):
    check(method in INTERVENTIONS, "Unsupported intervention")
    actor = getattr(policy, "actor", policy)
    check(policy.meta["forecasts"] == 641 and actor.sampling.samples == 64, "Search budget")
    if method == "clamp":
        alter_projection(actor, bounded)
    elif method == "global":
        actor.rule = replace(actor.rule, effect=0.0)
    else:
        actor.control = method
        if method == "smooth":
            actor.matched = {5 * k: basis(5 * k, 64, actor.device) for k in actor.noises}
        actor.choices = MethodType(alternative, actor)
        if hasattr(actor, "refine_bank"):
            actor.refine_bank = MethodType(alternative, actor)
    policy.meta["intervention"] = method
    return policy


def source(method, s):
    if method in ("previous", "aligned"):
        return loop_bench.path("hindsight", s)
    if method == "contact":
        return rollout_bench.source(unified_v2.CONTACT, s)
    check(method in METHODS, "Unknown method")
    return v2_fit.path(s)


def build(method, file, step):
    if method in ("previous", "aligned"):
        policy = combined.controller(file, interval=step)
        return Registered(policy) if method == "aligned" else policy
    if method == "contact":
        return rollout.controller(file, interval=step)
    if method == "v2":
        return unified_v2.controller(file, interval=step)
    policy = unified_v2._planner(file, "cpu", step)
    if method != "raw":
        intervene(policy, method)
    actor = adaptation.wrap(policy, policy.meta["v2_spec"]["estimator"])
    return actor if method == "raw" else Registered(actor)


def make(method, s, step, weights):
    file = source(method, s)
    check(digest(file) == weights[str(file)], "Changed weights")
    actor = build(method, file, step)
    check(
        actor.step == step
        and actor.meta["seed"] == s
        and actor.meta["parameters"] == combined.PARAMETERS
        and actor.meta["forecasts"] == 641
        and actor.meta["calibration_values"] == 1464,
        "Changed controller",
    )
    return actor
