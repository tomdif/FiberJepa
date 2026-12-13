"""One choice of pose score and one response rule across both camera rates."""

from __future__ import annotations

from dataclasses import asdict

from fiber.response import TRIALS, wrap
from fiber.uncertainty import build

from . import turn_methods, uncertainty_report
from .transcript import check
from .transfer_methods import weights

# Older controllers keep their exact clocks. The twelve variants share a fit.
STANDARD = ("unified", "rolling", "late")
# Each entry defines the camera interval, the score and whether to fit a correction.
EXTRA = {
    "wide": (5, "visible", False),
    "calibrate5": (5, "plain", True),
    "pose5": (5, "pose", False),
    "adaptive5": (5, "pose", True),
    "early": (10, "plain", False),
    "visible10": (10, "visible", False),
    "calibrate10": (10, "plain", True),
    "pose10": (10, "pose", False),
    "adaptive10": (10, "pose", True),
}
METHODS = (*STANDARD, *EXTRA)


def make(k, s, correction):
    check(correction in TRIALS and TRIALS[correction] is not None, "Unknown calibration")
    if k in STANDARD:
        return turn_methods.make(k, s, "cpu")
    step, score, apply = EXTRA[k]
    base = build(weights("unified", s), "cpu", step, score)
    return wrap(base, correction if apply else "original")


def metadata(prior, k, s, correction):
    if k in STANDARD:
        return dict(turn_methods.metadata(prior, k, s), device="cpu")
    step, score, apply = EXTRA[k]
    spec = uncertainty_report.metadata(prior, step, score, s, "cpu")
    if apply:
        spec.update(response=asdict(TRIALS[correction]))
    return spec
