"""Object-centered orientation and directional shape cues for a shared contact model.

A norm cannot distinguish objects mirrored across their centerline. Keep the
signed second image moment in the frame inferred from the third harmonic.
Its two coordinates replace the two magnitude-only measurements of the
directly controlled region. This preserves the network size.
"""

from __future__ import annotations

import torch
from torch import nn

from .harmonic import Aligned
from .shared.interaction import shape
from .shared.lens import Lens, View, inverse, reliability
from .shared.parts import conjugate, product
from .shared.roles import choose, orientation, pose


def describe(pair, signed):
    basic = shape(pair)
    if not signed:
        return basic
    region = pair[..., 1, :]
    axis = orientation(region)
    local = product(region[..., 4:6], conjugate(product(axis, axis)))
    return torch.cat((basic[..., :4], local, basic[..., 6:]), -1)


class Oriented(Lens):
    """Consume precisely the same images and fit one response using both views."""

    def __init__(self, old, signed):
        if type(old) is not Lens or type(signed) is not bool:
            raise ValueError("Expected an unmodified lens and an explicit context convention")
        nn.Module.__init__(self)
        self.measure = Aligned(old.measure.palette.detach().cpu()).to(old.measure.palette.device)
        self.measure.load_state_dict(old.measure.state_dict(), strict=True)
        self.roles = old.roles
        self.local = old.local
        self.signed = signed
        self.train(old.training)

    def read(self, now, goal):
        if not self.signed:
            return super().read(now, goal)
        # Preserve the standard assignment, response and confidence equations.
        # Keep the measured components in the object frame before reducing
        # the observations to the state and context used for all candidates.
        b = len(now)
        evidence = self.measure(torch.cat((now, goal)))
        first, last = self.roles.identify(evidence).chunk(2)
        c0, c1 = self.roles.confidence(evidence).chunk(2)
        indices = torch.where((c1 > c0)[:, None], last, first)
        observed = choose(torch.stack(evidence.chunk(2), 1), indices)
        z = pose(observed)
        context = describe(observed[:, 0], True)
        a0, a1 = self.roles.kernel(evidence).chunk(2)
        combined = (c0 + c1).clamp_min(1e-5)
        k = (a0 * c0[:, None, None] + a1 * c1[:, None, None]) / combined[:, None, None]
        back = inverse(k.view(b, 3, 5, 2).sum(1))
        mass = observed[..., 0]
        present = mass.amin((1, 2)) > 1.5
        confidence = (c0 * c1).sqrt()
        turn = observed[:, :, 1, 8:10].norm(dim=-1).amin(1).clamp(0, 1)
        return View(
            z[:, 0],
            z[:, 1],
            context,
            k,
            back,
            confidence,
            reliability(confidence) * present,
            turn,
            mass,
            reliability(c1),
        )
