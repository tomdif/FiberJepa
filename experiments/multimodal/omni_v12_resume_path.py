"""Treat the unused part of a plan as an action proposal with a visual clock.

Find where the latest image lies on the previously selected imagined path,
then resume from there. Every late proposal is evaluated again in the current
state. The new path replaces just one near-duplicate flow sample.
"""

from unittest.mock import patch

import torch

from . import omni_v12_recourse as base

KINDS = ["open", "shift", "resume", "mirror"]
EXTRA = 1
PREFIX = 4
WINDOW = 3


def candidate(prior, cursor):
    assert prior.shape == (4, 4, 8) and 0 <= cursor <= 3
    return torch.cat((prior[cursor:], torch.zeros_like(prior[:cursor])), 0)


def redundant(paths):
    # Only 15 non-anchor learned paths can be removed. Keep the first in a tie.
    assert paths.shape == (32, 4, 4, 8)
    with torch.autocast(device_type=paths.device.type, enabled=False):
        z = paths[:16].float().flatten(1, 2).cumsum(1).flatten(1)
        diff = (z[:, None] - z[None]).square().mean(-1)
        rows = torch.arange(16, device=z.device)
        dist = diff.masked_fill(rows[:, None] <= rows, torch.inf)
        return int(dist.flatten().argmin()) // 16


def position(kind, errors):
    assert kind in KINDS and errors.shape == (4,)
    if kind == "open":
        return None
    if kind == "shift":
        return 1
    nearest = int(errors.argmin())
    return 3 - nearest if kind == "mirror" else nearest


class Planner(base.Planner):
    def __init__(self, net, ssl, kind):
        assert kind in KINDS
        super().__init__(net, ssl, "open")
        self.policy = kind
        self.prior = None
        self.predicted = None

    @torch.inference_mode()
    def plan(self, x, g, axes):
        encode = self.encode
        pool = base.pool
        score = base.score
        log = {"errors": None, "cursor": None, "duplicate": None, "slot": None, "alternative": None}

        def read(img):
            z = encode(img)
            if self.prior is not None:
                d = (self.predicted.float() - z.float()).square().flatten(1).mean(1)
                log["errors"] = d.tolist()
                log["cursor"] = position(self.policy, d)
            return z

        def bank(*args):
            u, tails = pool(*args)
            if self.prior is None:
                return u, tails
            initial = torch.cat([u[:, None], tails], 1)
            i = redundant(initial)
            log["duplicate"] = i
            log["replaced"] = initial[i, :, :, :axes].tolist()
            if log["cursor"] is None:
                return u, tails
            log["slot"] = i
            alternate = candidate(self.prior, log["cursor"])
            log["alternative"] = alternate[:, :, :axes].tolist()
            initial[i] = alternate
            return initial[:, 0].contiguous(), initial[:, 1:].contiguous()

        def observe(z, target, pred, unc, cmds):
            v = score(z, target, pred, unc, cmds)
            best = int(v.argmin())
            self.prior = cmds[best].detach().clone()
            self.predicted = torch.cat([z, pred[best, :3]], 0)
            log["winning"] = self.prior[:, :, :axes].tolist()
            return v

        with (
            patch.object(self, "encode", read),
            patch.object(base, "pool", bank),
            patch.object(base, "score", observe),
        ):
            result = super().plan(x, g, axes)
        self.events[-1].update(**log)
        return result
