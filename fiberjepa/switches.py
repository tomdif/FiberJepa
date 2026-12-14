"""A change of coordinates for actions that act as commuting reflections.

Each operator acts on row vectors from the right. No topology, endpoint
encoder, action sequence or demonstration labels are needed by the compiler.
Only the square, independent case is supported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def binary_inverse(x):
    """Gauss-Jordan elimination modulo two. Fail on dependent generators."""
    a = np.asarray(x)
    if a.ndim != 2 or not len(a) or a.shape[0] != a.shape[1] or not np.isin(a, [0, 1]).all():
        raise ValueError("Expected a nonempty square matrix of bits")
    n = len(a)
    augmented = np.column_stack((a, np.eye(n, dtype=bool))).astype(bool)
    for j in range(n):
        pivots = np.flatnonzero(augmented[j:, j])
        if not len(pivots):
            raise ValueError("Dependent actions have no unique inverse")
        k = j + int(pivots[0])
        augmented[[j, k]] = augmented[[k, j]]
        rows = augmented[:, j].copy()
        rows[j] = False
        augmented[rows] ^= augmented[j]
    return augmented[:, n:].astype(np.uint8)


def parity(bits, matrix):
    """Apply a binary linear map. Even at overflow, low-bit parity is preserved."""
    # Work in FP64 to use a dense BLAS implementation for large batches.
    z = np.asarray(bits, dtype=np.float64) @ matrix
    return (z.astype(np.uint64) & 1).astype(bool)


@dataclass(frozen=True)
class SwitchSpace:
    """A basis of joint eigenvectors, their sign changes, and the inverse over GF(2)."""

    basis: np.ndarray
    signature: np.ndarray
    inverse: np.ndarray
    tolerance: float

    def project(self, x):
        v = np.asarray(x)
        if (
            v.ndim < 1
            or v.shape[-1] != len(self.basis)
            or v.dtype.kind not in "ifu"
            or not np.isfinite(v).all()
        ):
            raise ValueError("Expected finite vectors in the fitted space")
        y = np.asarray(v, dtype=float) @ self.basis
        if not np.isfinite(y).all() or np.min(abs(y), initial=np.inf) <= self.tolerance:
            raise ValueError("Zero projection makes at least one action unobservable")
        return y

    def coordinates(self, x):
        """One binary coordinate per action, defined up to constant complements."""
        return parity(self.project(x) < 0, self.inverse)

    def presses(self, start, goal):
        """All presses on a shortest path. Any set bit is an optimal next action."""
        x, y = self.project(start), self.project(goal)
        if not np.allclose(abs(x), abs(y), atol=self.tolerance, rtol=self.tolerance):
            raise ValueError("Incompatible endpoints lie on different orbits")
        return parity((x < 0) != (y < 0), self.inverse)

    def distance(self, start, goal):
        return self.presses(start, goal).sum(-1)


def discover(operators, *, tolerance=1e-7):
    """Split eigenspaces recursively to avoid choosing an arbitrary weighted sum.

    Within each space left by the earlier actions, a new involution either
    splits the space or acts by a constant sign. Reject an invalid joint basis.
    """
    m = np.asarray(operators)
    if (
        m.ndim != 3
        or not len(m)
        or m.shape != (len(m),) * 3
        or m.dtype.kind not in "ifu"
        or not np.isfinite(m).all()
        or not 0 < tolerance < 0.1
    ):
        raise ValueError("Expected n real, finite, n by n operators")
    m = m.astype(float)
    eye = np.eye(len(m))
    if max(np.abs(m - m.transpose(0, 2, 1)).max(), np.abs(m @ m - eye).max()) > tolerance:
        raise ValueError("Operators must be symmetric involutions")
    spaces = [eye]
    for op in m:
        pieces = []
        for b in spaces:
            w, q = np.linalg.eigh(b.T @ op @ b)
            if np.abs(abs(w) - 1).max() > tolerance:
                raise ValueError("Operators must commute")
            for side in (w < 0, w >= 0):
                if side.any():
                    pieces.append(b @ q[:, side])
        spaces = pieces
    if len(spaces) != len(m):
        raise ValueError("Indistinguishable signatures")
    basis = np.column_stack(spaces)
    diag = basis.T @ m @ basis
    signs = np.where(np.diagonal(diag, axis1=1, axis2=2) < 0, -1.0, 1.0)
    if (
        max(np.abs((basis.T @ basis) - eye).max(), np.abs(diag - signs[:, None, :] * eye).max())
        > tolerance
    ):
        raise ValueError("No common system of reflection axes")
    signature = (signs < 0).astype(np.uint8)
    return SwitchSpace(basis, signature, binary_inverse(signature).astype(float), tolerance)
