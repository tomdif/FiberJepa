"""After the last release, separate the decision to refine from the decision to leave."""

from __future__ import annotations

import numpy as np

from . import dense, withdraw
from . import protocol as p

TARGET = 0.008
MAX_EXTRA = 12
KEEP = 190


def again(x, g, steps, used, limit):
    """Regrasp the worst remaining miss while there is time for a short transfer."""
    return used < MAX_EXTRA and steps + KEEP < limit and p.errors(x, g).max() > TARGET


class Inspect(withdraw.Release):
    def __init__(self, base, limit, corrections=True):
        super().__init__(base, True)
        self.limit = limit
        self.corrections = corrections

    def reset(self):
        super().reset()
        self.calls = 0
        self.retries = 0

    def __call__(self, x, g):
        self.calls += 1
        if (
            self.corrections
            and self.check
            and self.start is None
            and dense.ready(x, g, self.base.stage)
            and again(x, g, self.calls, self.retries, self.limit)
        ):
            # The transport layer already chooses the worst residual when
            # all positions are within its normal completion threshold.
            self.retries += 1
            self.check = False
        return super().__call__(x, g)


def tracking():
    from fiber.multi.policy import metric

    from .transport import Transport

    class Track(Transport):
        """Use the carried cube as feedback during the drop."""

        def targets(self, obs, arm):
            desired, yaw, fingers, speed = super().targets(obs, arm)
            if self.stage == "lower_for_drop":
                block = metric(p.positions(obs.image)[self.block])
                wrist = metric(arm[12:15])
                offset = block[:2] - wrist[:2]
                if np.linalg.norm(offset) < 0.025:
                    desired = desired.copy()
                    desired[:2] -= np.clip(offset, -0.006, 0.006)
            return desired, yaw, fingers, speed

    return Track
