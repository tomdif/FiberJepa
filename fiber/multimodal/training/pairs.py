"""Mean and difference coordinates for pairs of observations of the same event."""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F


class Components(NamedTuple):
    center: Tensor
    deviation: Tensor


def components(x: Tensor) -> Components:
    """Split a [pairs, 2, features] tensor into its mean and signed residual.

    Adding and subtracting the residual restores the two inputs. For equal
    length inputs the center and deviation are orthogonal. Swapping a pair
    reverses the deviation while keeping the center fixed.
    """
    if x.ndim != 3 or x.shape[1] != 2 or min(x.shape) < 1 or not x.is_floating_point():
        raise ValueError("Use floating point [pairs, 2, features]")
    a, b = x.unbind(1)
    return Components((a + b) * 0.5, (a - b) * 0.5)


def direction(x: Tensor, *, deviation: bool) -> Tensor:
    """Return unit centers or both orientations of each residual for matching.

    Use an explicit norm floor near coincident or opposite observations.
    Including both signs prevents the orientation of another pair from
    changing the candidate set. Corresponding pairs must stay aligned.
    """
    center, delta = components(x)
    v = torch.cat((delta, -delta)) if deviation else center
    return F.normalize(v, dim=-1, eps=0.05)
