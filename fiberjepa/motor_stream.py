"""Branch a proposed motor trajectory without advancing the shared observation."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from fiber.multimodal.signals import CHANNELS

from .motor import Motor, Observation


class Cursor(NamedTuple):
    """Incremental state for evaluating many prefixes after one observation."""

    gain: Tensor
    memory: Tensor
    active: Tensor


def begin(net: Motor, observation: Observation) -> Cursor:
    if net.mode == "mean":
        raise ValueError("The mean-only control requires the entire prefix")
    x, seen, t, contact, old, act, z = observation
    mask = torch.cat((seen.float(), contact.float(), act.float()), -1)
    g = (net.gain(mask) @ net.kernel.flatten(1)).reshape(-1, CHANNELS, CHANNELS)
    if net.mode == "plain":
        g = torch.zeros_like(g)
    z = (
        z * math.sqrt(z.shape[-1])
        if net.mode not in ("numeric", "teacher")
        else torch.zeros_like(z)
    )
    values = torch.cat(
        (
            mask,
            x.masked_fill(~seen, 0),
            t.masked_fill(~contact, 0),
            old.masked_fill(~act[:, None], 0).flatten(1),
            z,
        ),
        -1,
    )
    return Cursor(g, net.init(values).unsqueeze(0).contiguous(), act)


def advance(net: Motor, cursor: Cursor, u: Tensor):
    """Return one change in standardized units and an independent new cursor."""
    g, h, act = cursor
    if u.shape != act.shape:
        raise ValueError("Expected a padded action batch")
    u = u.masked_fill(~act, 0.0)
    d = torch.bmm(u.unsqueeze(1), g).squeeze(1)
    v = torch.cat((u, d), 1)
    path, hidden = net.step(v.unsqueeze(1), h)
    move = d + net.change(torch.cat((path[:, 0], v), 1))
    return move, Cursor(g, hidden, act)
