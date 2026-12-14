"""A four-coordinate planar goal probe for a frozen predictor.

The first pair encodes direction. The second pair encodes the unoriented
axis. A single linear map supplies both pairs regardless of the input sensor.
Angles are in radians and positive turns take the first axis to the second.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import normalize


def _check(x: Tensor, width: int):
    if x.ndim < 1 or not x.is_floating_point() or x.shape[-1] != width:
        raise ValueError(f"Expected floating vectors of width {width}")


def lift(directions: Tensor) -> Tensor:
    """Map a nonzero heading onto a circle and its second harmonic."""
    _check(directions, 2)
    if not torch.isfinite(directions).all() or (directions.norm(dim=-1) < 1e-8).any():
        raise ValueError("Use nonzero finite headings")
    x, y = normalize(directions, dim=-1).unbind(-1)
    return torch.stack((x, y, x * x - y * y, 2 * x * y), dim=-1)


def turn(code: Tensor, angle: float | Tensor) -> Tensor:
    """Rotate by angle and twice angle. Leading dimensions can broadcast."""
    _check(code, 4)
    a = torch.as_tensor(angle, device=code.device, dtype=code.dtype)
    c, s = a.cos(), a.sin()
    u, v = c * c - s * s, 2 * s * c
    x, y, h, k = code.unbind(-1)
    return torch.stack((c * x - s * y, s * x + c * y, u * h - v * k, v * h + u * k), -1)


def read(code: Tensor, *, axis=True) -> Tensor:
    """Combine the first pair with its reflection. Return a unit vector, or zero if undefined."""
    _check(code, 4)
    if not axis:
        return normalize(code[..., :2], dim=-1, eps=1e-8)
    x, y, h, k = code.unbind(-1)
    combined = torch.stack((x + h * x + k * y, y + k * x - h * y), dim=-1)
    return normalize(combined, dim=-1, eps=1e-8)


@dataclass(frozen=True)
class Heading:
    """Ridge readout with four outputs and a common intercept."""

    weight: Tensor
    bias: Tensor

    def __post_init__(self):
        w, b = self.weight, self.bias
        if (
            w.ndim != 2
            or w.shape[0] < 1
            or w.shape[1] != 4
            or b.shape != (4,)
            or w.dtype != b.dtype
            or w.device != b.device
        ):
            raise ValueError("Expected matching [width,4] weight and [4] bias")
        if not w.is_floating_point() or not torch.isfinite(w).all() or not torch.isfinite(b).all():
            raise ValueError("Nonfinite or nonfloating coefficients")

    @classmethod
    def fit(cls, hidden: Tensor, directions: Tensor, penalty: float = 0.01):
        """Fit on CPU in float64. Directions need only specify the intended heading."""
        if hidden.ndim != 2 or len(hidden) < 2 or directions.shape != (len(hidden), 2):
            raise ValueError("One heading per example is required")
        if (
            not hidden.is_floating_point()
            or not torch.isfinite(hidden).all()
            or not 0 < penalty < float("inf")
        ):
            raise ValueError("Invalid hidden states or penalty")
        x = hidden.detach().cpu().double()
        y = lift(directions.detach().cpu().double())
        xm, ym = x.mean(0), y.mean(0)
        a = x - xm
        gram = a.T @ a
        strength = penalty * gram.diagonal().mean()
        if strength <= 0:
            raise ValueError("Collapsed states")
        gram.diagonal().add_(strength)
        weight = torch.linalg.solve(gram, a.T @ (y - ym))
        return cls(weight, ym - xm @ weight)

    def __call__(self, hidden: Tensor) -> Tensor:
        _check(hidden, self.weight.shape[0])
        return hidden @ self.weight.to(hidden) + self.bias.to(hidden)

    def steer(self, hidden: Tensor, angle: float | Tensor) -> Tensor:
        """A continuous prediction, without decoding or replacing a written command."""
        return read(turn(self(hidden), angle))
