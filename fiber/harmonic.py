"""Resolve a three-fold visual rotation ambiguity using shape moments alone.

The third harmonic determines an orientation only up to a third of a turn.
The product of the third moment and the conjugate second normally selects a
branch. When it lies near a boundary, small pixel errors can jump 120 degrees.
Reverse that coarse direction if its third power opposes the measured third
harmonic by more than 120 degrees. The refined axis still comes from the same
third harmonic. The sign choice is invariant to a rotation of the image.
"""

from __future__ import annotations

import torch

from .shared.parts import Parts, product


def align(evidence):
    """Reorient the coarse cue without changing its magnitude or any moment."""
    third, cue = evidence[..., 6:8], evidence[..., 8:10]
    root = product(product(cue, cue), cue)
    alignment = (root * third).sum(-1, keepdim=True)
    size = root.square().sum(-1, keepdim=True) * third.square().sum(-1, keepdim=True)
    reverse = (alignment < 0) & (4 * alignment.square() > size)
    return torch.cat([evidence[..., :8], torch.where(reverse, -cue, cue)], -1)


class Aligned(Parts):
    @torch.no_grad()
    def forward(self, rgb):
        return align(super().forward(rgb))


def install(lens):
    """Use the original fitted palette, camera grid, roles and predictors."""
    if type(lens.measure) is not Parts:
        raise ValueError("Expected the common region reader")
    old = lens.measure
    reader = Aligned(old.palette.detach().cpu()).to(old.palette.device)
    reader.load_state_dict(old.state_dict(), strict=True)
    reader.train(old.training)
    lens.measure = reader
    return lens
