"""A shared continuous heading readout with local corrections near labeled anchors.

Only the hidden vector enters a prediction. Distances are squared Euclidean
distances in the original decoder coordinates. The output is an unnormalized
two-vector so a nearly zero resultant can be detected by a downstream caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .harmonics import Heading


@dataclass(frozen=True)
class RadialHeading:
    """Interpolate between a global linear rule and fixed local headings.

    Anchor order is immaterial provided each center keeps its direction. The
    first softmax logit, for the global rule, is always zero. A center at
    squared distance radius2 has the same weight as the global rule.
    """

    weight: Tensor
    bias: Tensor
    centers: Tensor
    directions: Tensor
    radius2: float
    variance: float

    def __post_init__(self):
        w, b, c, d = self.weight, self.bias, self.centers, self.directions
        if (
            w.ndim != 2
            or w.shape[1] != 2
            or not w.shape[0]
            or b.shape != (2,)
            or c.ndim != 2
            or not c.shape[0]
            or c.shape[1] != w.shape[0]
            or d.shape != (c.shape[0], 2)
        ):
            raise ValueError(
                "Use a [width,2] map, two offsets and matching center and direction rows"
            )
        if any(
            x.device != w.device
            or x.dtype != w.dtype
            or not x.is_floating_point()
            or not torch.isfinite(x).all()
            for x in (w, b, c, d)
        ):
            raise ValueError("Coefficients must be finite and share a floating dtype and device")
        if not torch.allclose(
            d.double().norm(dim=-1),
            torch.ones(len(d), device=d.device, dtype=torch.float64),
            atol=1e-5,
            rtol=0,
        ):
            raise ValueError("Each local direction must have unit norm")
        if not 0 < self.radius2 < math.inf or not 0 < self.variance < math.inf:
            raise ValueError("Radius and variance must be positive and finite")

    @classmethod
    def fit(
        cls,
        states: Tensor,
        directions: Tensor,
        anchors: int,
        *,
        sharpness: float = 32.0,
        penalty: float = 0.01,
    ):
        """Calibrate on [scene, query, feature], with anchor queries first.

        The remaining queries calibrate continuous directions. No outcomes
        from candidate actions or evaluation observations are used here.
        """
        if (
            states.ndim != 3
            or len(states) < 2
            or directions.shape != (states.shape[1], 2)
            or type(anchors) is not int
            or not 1 <= anchors < states.shape[1]
            or not 0 < sharpness < math.inf
            or not states.is_floating_point()
            or not directions.is_floating_point()
        ):
            raise ValueError("Expected multiple scenes with anchor and continuous queries")
        x = states.detach().cpu().double()
        u = directions.detach().cpu().double()
        linear = Heading.fit(x.flatten(0, 1), u.repeat(len(x), 1), penalty)
        c = x[:, :anchors].mean(0)
        near = (x[:, :anchors] - c).square().sum(-1).mean()
        far = (x[:, anchors:, None] - c).square().sum(-1).amin(-1).mean()
        if not 0 < near < far:
            raise ValueError("Anchor neighborhoods are not separated at calibration")
        return cls(
            linear.weight[:, :2].clone(),
            linear.bias[:2].clone(),
            c,
            torch.nn.functional.normalize(u[:anchors], dim=-1),
            float((near + far) / 2),
            float(near / sharpness),
        )

    def project(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Return the linear output and one squared distance per local center."""
        if (
            hidden.ndim < 1
            or hidden.shape[-1] != self.weight.shape[0]
            or not hidden.is_floating_point()
        ):
            raise ValueError("Wrong decoder width or dtype")
        if hidden.dtype in (torch.bfloat16, torch.float16):
            hidden = hidden.float()
        linear = hidden @ self.weight.to(hidden) + self.bias.to(hidden)
        dist = (hidden.unsqueeze(-2) - self.centers.to(hidden)).square().sum(-1)
        return linear, dist

    def mixture(self, distances: Tensor) -> Tensor:
        """Return global and local probabilities in that order."""
        if (
            distances.ndim < 1
            or distances.shape[-1] != len(self.centers)
            or not distances.is_floating_point()
        ):
            raise ValueError("One squared distance per center is required")
        logits = (self.radius2 - distances) / (2 * self.variance)
        return torch.softmax(torch.cat((torch.zeros_like(logits[..., :1]), logits), -1), -1)

    def combine(self, linear: Tensor, distances: Tensor) -> Tensor:
        if (
            linear.shape != (*distances.shape[:-1], 2)
            or linear.dtype != distances.dtype
            or linear.device != distances.device
        ):
            raise ValueError("Expected compatible distances and heading vectors")
        p = self.mixture(distances)
        return p[..., :1] * linear + p[..., 1:] @ self.directions.to(linear)

    def __call__(self, hidden: Tensor) -> Tensor:
        return self.combine(*self.project(hidden))
