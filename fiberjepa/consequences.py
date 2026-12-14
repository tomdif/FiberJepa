"""Read desired actions in coordinates supplied by a predictor's own responses.

A probe and its negative form a finite difference. The shared predictor first
estimates consequences for the probes. Its goal responses to those imagined
consequences furnish a second set of measurements in the same coordinates.
No observed outcomes or per-sensor coefficients enter the local solve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


def ring(count: int, *, radius: float = 1.0, offset: float = 0.0, device=None, dtype=torch.float32):
    """Return antipodally paired vectors. The second half negates the first."""
    if (
        type(count) is not int
        or count < 4
        or count % 2
        or not 0 < radius < math.inf
        or not math.isfinite(offset)
    ):
        raise ValueError("Use an even count of at least four and a positive radius")
    theta = offset + torch.arange(count // 2, device=device, dtype=torch.float64) * (
        2 * math.pi / count
    )
    x = radius * torch.stack((theta.cos(), theta.sin()), -1)
    return torch.cat([x, -x]).to(dtype=dtype)


@dataclass(frozen=True)
class LocalResponse:
    """An affine response model fitted independently in every context.

    For probes A and responses Y, B minimizes ||A B - (Y - mean Y)||.
    Decoding a new vector z solves for the command u whose predicted change
    u B best approximates z - mean Y, with a small relative L2 penalty.
    """

    center: Tensor
    jacobian: Tensor
    inverse: Tensor

    @classmethod
    def fit(cls, probes: Tensor, responses: Tensor, *, penalty: float = 1e-3):
        """Use probes [2k, axes] and corresponding responses [..., 2k, features]."""
        if (
            probes.ndim != 2
            or not probes.shape[1]
            or len(probes) < 2 * probes.shape[1]
            or len(probes) % 2
            or responses.ndim < 2
            or responses.shape[-2] != len(probes)
            or not responses.shape[-1]
            or not 0 < penalty < math.inf
        ):
            raise ValueError("Use enough positive and negative probes and a finite regularizer")
        if any(
            not x.is_floating_point() or not torch.isfinite(x).all() for x in (probes, responses)
        ):
            raise ValueError("Non-finite or non-floating calibration")
        dtype = torch.float64 if responses.dtype == torch.float64 else torch.float32
        y = responses.to(dtype=dtype)
        a, b = probes.to(y).chunk(2, 0)
        if (
            not torch.allclose(a, -b, atol=1e-7, rtol=1e-6)
            or torch.linalg.matrix_rank(a) < a.shape[1]
        ):
            raise ValueError("Probe pairs must negate one another and span action space")
        yp, ym = y.chunk(2, -2)
        delta = (yp - ym) / 2
        # Project onto only those components that are odd under action reversal.
        basis = torch.linalg.solve(a.T @ a, a.T)
        local = basis @ delta
        gram = local @ local.transpose(-1, -2)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(torch.finfo(dtype).eps)
        reg = (
            penalty * scale[..., None, None] * torch.eye(a.shape[1], dtype=y.dtype, device=y.device)
        )
        decoder = torch.linalg.solve(gram + reg, local).transpose(-1, -2)
        return cls(y.mean(-2, keepdim=True), local, decoder)

    def __call__(self, observed: Tensor) -> Tensor:
        """Map [..., queries, features] to [..., queries, axes] in probe units."""
        if (
            observed.ndim < 2
            or observed.shape[-1] != self.center.shape[-1]
            or not observed.is_floating_point()
        ):
            raise ValueError("Expected a query axis and the calibrated feature width")
        return (observed.to(self.center) - self.center) @ self.inverse

    def residual(self, observed: Tensor) -> Tensor:
        """Fraction of each query vector left unexplained by the local linear changes."""
        pred = self(observed) @ self.jacobian
        delta = observed.to(self.center) - self.center
        return torch.linalg.vector_norm(pred - delta, dim=-1) / torch.linalg.vector_norm(
            delta, dim=-1
        ).clamp_min(1e-8)
