"""Condition half the existing learned paths on the duration of this plan."""

from __future__ import annotations

import torch

CONDITION = {"index_start": 0, "stride": 2, "minimum": 10, "samples": 32}


def mixed(lengths):
    """Keep the other half of the requested demonstration lengths unchanged."""
    result = {}
    for blocks, values in lengths.items():
        if type(blocks) is not int or blocks <= 0 or values.shape != (64,):
            raise ValueError("Expected a 64-path duration schedule indexed by five-move blocks")
        request = values.clone()
        request[::2] = max(10, 5 * blocks)
        result[blocks] = request
    return result


def install(controller):
    """Install before wrapping with response correction or tracing."""
    actor = getattr(controller, "actor", controller)
    if actor.draw.shape[0] != 64 or "duration" in controller.meta:
        raise ValueError("Expected the unmodified proposal schedule")
    if not all(torch.is_floating_point(x) for x in actor.lengths.values()):
        raise ValueError("Expected continuous durations")
    actor.lengths = mixed(actor.lengths)
    if hasattr(actor, "second"):
        actor.second = mixed(actor.second)
    controller.meta["duration"] = dict(CONDITION)
    return controller
