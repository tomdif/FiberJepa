"""Use unchanged weights and compare responses to the same unexpected event."""

from __future__ import annotations

from typing import NamedTuple

from fiber import adaptation
from fiber import unified_v2 as v2
from fiber.registration import Registered

from . import outline_methods as earlier
from .challenge import digest
from .transcript import check
from .v2_fit import path

METHODS = ("previous", "uncorrected", "ordinary", "adaptive", "paired")


def selected(estimator):
    """An ordinary practice win leaves the full policy unchanged."""
    check(estimator in adaptation.TRIALS, "Unknown estimator")
    return "both" if estimator == "ordinary" else estimator


class History(NamedTuple):
    elapsed: int
    state: object


class Common:
    """Experimental fork with an explicit shared prefix.

    Both sides run the same ordinary policy until the first observation of
    a command affected by the reversal. State includes all old sufficient
    statistics. The deployed agent never receives this wrapper.
    """

    def __init__(self, planner, choice):
        self.control = adaptation.wrap(planner, "ordinary")
        self.treatment = adaptation.wrap(planner, choice)
        self.step = planner.step
        self.device = planner.device
        self.meta = dict(
            self.control.meta, fork=dict(first_observation=40 + self.step, update=choice)
        )

    def recurrent(self, obs, memory):
        times = {v.elapsed if v is not None else 0 for v in memory}
        check(len(times) == 1, "Require synchronized decisions")
        elapsed = times.pop()
        check(bool(obs.replan) == bool(elapsed), "Observation phase")
        policy = self.control if elapsed <= 40 else self.treatment
        prev = [v.state if v is not None else None for v in memory]
        actions, state = policy.recurrent(obs, prev)
        return actions, [History(elapsed + self.step, v) for v in state]


def source(k, s):
    check(k in METHODS, "Unknown controller")
    return earlier.source("previous", s) if k == "previous" else path(s)


def build(method, file, step):
    if method == "previous":
        return earlier.build(method, file, step)
    planner = v2._planner(file, "cpu", step)
    choice = selected(planner.meta["v2_spec"]["estimator"])
    if method == "uncorrected":
        return Registered(planner)
    if method == "paired":
        return Registered(Common(planner, choice))
    check(method in ("ordinary", "adaptive"), "Unknown update")
    return Registered(adaptation.wrap(planner, choice if method == "adaptive" else "ordinary"))


def make(method, s, step, weights):
    file = source(method, s)
    check(digest(file) == weights[str(file)], "Changed weights")
    model = build(method, file, step)
    check(
        model.step == step
        and model.meta["seed"] == s
        and model.meta["forecasts"] == 641
        and model.meta["parameters"] == v2.PARAMETERS
        and model.meta["calibration_values"] == 1464,
        "Policy",
    )
    return model
