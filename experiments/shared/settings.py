"""Uniform development controls for the regional prediction experiment."""

from dataclasses import replace

from fiber.shared.passage import Passage, Search
from fiber.shared.tracker import PROBES, Plan, load

BASIC = PROBES["second"]
QUIET = replace(BASIC, drift=0.08, image=0.01)
ARC = Search(bends=16, via=16, approach=80, again=12, correct=1.0, rescue=True)
TRIALS = {
    "arc": ARC,
    "no_reuse": replace(ARC, reuse=False),
    "arc_moves": replace(ARC, image=0.0),
    "arc_without_local": replace(ARC, effect=0.0),
    "arc_no_gain": replace(ARC, correct=0.0),
    "arc_unscaled": replace(ARC, fade=False),
    "arc_memoryless": replace(ARC, memory=False, reuse=False),
    "arc_smooth": replace(ARC, approach=0, via=0, bends=64),
    "arc_detour": replace(ARC, approach=0, via=96, bends=16),
    "arc_early": replace(ARC, approach=96, via=0, bends=16),
    "arc_compact": replace(ARC, bends=4, via=4, approach=20, again=2),
    "arc_light": replace(ARC, bends=8, via=8, approach=40, again=6),
    "arc_hard": replace(ARC, robust=1.0),
    "arc_exact": replace(ARC, local_bias=0.5, keep_angle=1.5),
    "arc_refresh": replace(ARC, approach=112, via=0, bends=8),
    "arc_unfixed": replace(ARC, free=True),
    "return": replace(ARC, local_bias=1.0),
    "angle": replace(ARC, keep_angle=2.0),
    "decay": replace(ARC, approach=0, bends=24, via=80, local_bias=1.0),
    "arcwide": replace(ARC, via=80, approach=144, bends=48, again=24),
    "arcflow": replace(ARC, bends=8, shapes=8),
    "bank": replace(ARC, via=48, bends=8, approach=64, keep_angle=1.5, local_bias=0.6),
    "quiet": QUIET,
    "image_only": replace(BASIC, effect=0.0),
    "no_image": replace(BASIC, image=0.0),
    "no_prior": replace(BASIC, image=0.0, drift=0.0),
    "no_retarget": replace(BASIC, correct=0.0),
    "no_fade": replace(BASIC, fade=False),
    "no_rescue": replace(BASIC, rescue=False),
    "memoryless": replace(BASIC, memory=False),
    "via": replace(QUIET, bends=0, via=128),
    "reach": replace(QUIET, bends=0, via=128, correct=4),
    "large": replace(QUIET, bends=64, via=256, again=32),
    "wider": replace(QUIET, strength=2),
    "high": replace(BASIC, strength=2),
    "single": replace(BASIC, bends=0, via=0, again=0),
}


def build(path, device, name):
    net, info = load(path)
    cls = Passage if isinstance(TRIALS[name], Search) else Plan
    return cls(net, device, TRIALS[name], info)
