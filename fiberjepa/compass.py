"""Rigid quarter turns in a small subspace of one frozen decoder.

The discovery step accepts four unordered anchor vectors and two independent
directions that orient their plane. Deployment requires only a center, two axes,
one additional orthogonal coordinate and the requested signed quarter turns.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
import torch

CYCLES = tuple((0, *q) for q in permutations((1, 2, 3)))


def anchors(centers):
    pts = np.asarray(centers, np.float64)
    if pts.ndim != 2 or len(pts) != 4 or pts.shape[1] < 3 or not np.isfinite(pts).all():
        raise ValueError("Expected four finite command centers in at least three dimensions")
    x = pts - pts.mean(0)
    _, s, v = np.linalg.svd(x, full_matrices=False)
    if s[2] <= s[0] * 1e-8:
        raise ValueError("The four centers must be affinely independent")
    return pts.mean(0), v[:3].T


def plane(centers, response):
    """Closest two-frame to a pair of direction probes, restricted to the word span."""
    origin, b = anchors(centers)
    field = np.asarray(response, np.float64)
    if field.shape != (2, len(origin)) or not np.isfinite(field).all():
        raise ValueError("Expected two finite motor responses")
    u, s, v = np.linalg.svd(field @ b, full_matrices=False)
    if s[1] <= 1e-8 * s[0]:
        raise ValueError("Ambiguous motor orientation")
    return b @ (u @ v).T


def areas(centers, oriented):
    """Signed double areas in the order given by CYCLES."""
    center, _ = anchors(centers)
    q = np.asarray(oriented, np.float64)
    if (
        q.shape != (len(center), 2)
        or not np.isfinite(q).all()
        or not np.allclose(q.T @ q, np.eye(2), atol=1e-6)
    ):
        raise ValueError("Expected two orthonormal directions")
    z = ((np.asarray(centers) - center) @ q)[np.array(CYCLES)]
    x, y = z[..., 0], z[..., 1]
    return (x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(1)


def recover(centers, oriented):
    a = areas(centers, oriented)
    ranking = np.argsort(a)
    if a[ranking[-1]] - a[ranking[-2]] <= 1.0e-9 * np.max(np.abs(a)):
        raise ValueError("No unique orientation among possible cycles")
    return CYCLES[ranking[-1]]


@dataclass(frozen=True)
class Compass:
    """A signed quarter turn requiring no word identity at inference."""

    center: torch.Tensor
    frame: torch.Tensor

    def __post_init__(self):
        c, q = self.center, self.frame
        if (
            c.ndim != 1
            or q.shape != (len(c), 3)
            or c.dtype != q.dtype
            or not c.is_floating_point()
            or c.device != q.device
            or not torch.isfinite(c).all()
            or not torch.isfinite(q).all()
        ):
            raise ValueError("Expected a finite center and a three-column frame")
        if not torch.allclose(
            q.cpu().double().T @ q.cpu().double(),
            torch.eye(3, dtype=torch.float64),
            atol=2.0e-6,
            rtol=2.0e-6,
        ):
            raise ValueError("Directions must be orthonormal")

    @classmethod
    def from_axes(cls, centers, oriented, *, device="cpu", dtype=torch.float32):
        c, b = anchors(centers)
        q = np.asarray(oriented, np.float64)
        if (
            q.shape != (len(c), 2)
            or not np.allclose(q.T @ q, np.eye(2), atol=1.0e-7)
            or not np.allclose(b @ (b.T @ q), q, atol=1.0e-7)
        ):
            raise ValueError("Expected an orthonormal frame in the span of the word centers")
        third = b @ np.cross(b.T @ q[:, 0], b.T @ q[:, 1])
        a = np.column_stack((q, third / np.linalg.norm(third)))
        return cls(
            torch.as_tensor(c, device=device, dtype=dtype),
            torch.as_tensor(a, device=device, dtype=dtype),
        )

    @classmethod
    def ordered(cls, centers, order, **kwargs):
        if not all(
            isinstance(i, (int, np.integer)) and not isinstance(i, bool) for i in order
        ) or sorted(order) != list(range(4)):
            raise ValueError("A cycle must visit each of the four centers once")
        p = np.asarray(centers, np.float64)[list(order)]
        return cls.from_axes(centers, plane(centers, p[:2] - p[2:]), **kwargs)

    @classmethod
    def discover(cls, centers, response, **kwargs):
        """Infer the cycle from unordered written effects and signed motor differences."""
        return cls.ordered(centers, recover(centers, plane(centers, response)), **kwargs)

    def encode(self, query):
        if (
            query.ndim == 0
            or query.shape[-1:] != self.center.shape
            or query.device != self.center.device
            or query.dtype != self.center.dtype
        ):
            raise ValueError("Query and frame must agree in device, dtype and width")
        return (query - self.center) @ self.frame

    def turn(self, query, steps=1, *, flip=True):
        """Return the edited query. Positive steps take the first axis to the second."""
        if type(steps) is not int or type(flip) is not bool:
            raise ValueError("Use integer quarter turns and a boolean flip flag")
        z = self.encode(query)
        n = steps % 4
        if n == 0:
            return query.clone()
        x, y, r = z.unbind(-1)
        if n == 2:
            result = (-x, -y, r)
        else:
            sign = 1 if n == 1 else -1
            result = (-sign * y, sign * x, -r if flip else r)
        return query + (torch.stack(result, -1) - z) @ self.frame.T
