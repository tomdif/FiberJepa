"""Give the fingertip time to get around an object before another withdrawal."""

from __future__ import annotations

import numpy as np

from .geometry import Inertia


def can_withdraw(tick, previous, distance, single, moving):
    """Unchanged rule for composite shapes. Require an approach window otherwise."""
    wait = tick - previous >= 15
    if moving:
        wait &= (distance < 38) | (tick - previous >= 30)
    return wait | ~single


class Space(Inertia):
    """Prevent repeated three-command withdrawals every five commands."""

    moving = False

    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.last = np.full_like(self.offset, -20)
        self.anchor = self.p.copy()

    def observe(self, images):
        x, g = super().observe(images)
        if self.tick % 5 == 0:
            travel = np.linalg.norm(x[:, :2] - self.anchor, axis=-1)
            allow = can_withdraw(self.tick, self.last, travel, self.single, self.moving)
            # Reposition computed the initial directions and incremented
            # releases. Keep its alternating sign for actual maneuvers only.
            self.releases -= self.move & ~allow
            self.move &= allow
            self.last[self.move] = self.tick
            self.anchor = x[:, :2].copy()
        return x, g


class Motion(Space):
    """Use the same controller with the motion-only training objective."""

    motion_only = True


class Quiet(Space):
    moving = True
