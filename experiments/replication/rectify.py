"""Estimate a planar square from one RGB image of a bordered board.

Geometry is entirely in input pixel coordinates except for the returned
normalized sampling matrix. No camera, shape, or scene object is needed.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

SIZE = 224
SIGNS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
NOMINAL = SIGNS * (501.0 / 512.0)  # 512-unit board with border centers at 5 and 506.


def homography(source, target):
    """Map four ordered 2-D points onto another four by homogeneous division."""
    u = np.column_stack((source, np.ones(4)))
    z = np.zeros_like(u)
    a = np.block([[u, z], [z, u]])
    b = np.vstack((target[:, 0:1] * source, target[:, 1:2] * source))
    h = np.linalg.solve(np.column_stack((a, -b)), target.T.ravel())
    return np.append(h, 1.0).reshape(3, 3)


def project(matrix, points):
    h = np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]
    return h[..., :2] / h[..., 2:]


def border_line(points, weight, start, end):
    """Fit the center of a gray edge, excluding antialiased corner caps."""
    u = end - start
    scale = np.linalg.norm(u)
    if scale < 65:
        raise ValueError("No distinct edge")
    direction = u / scale
    coordinate = (points - start) @ direction
    offset = (points - start) @ np.array([-direction[1], direction[0]])
    active = (np.abs(offset) <= 4.0) & (coordinate >= 0.1 * scale) & (coordinate <= 0.9 * scale)
    if active.sum() < 40:
        raise ValueError("Sparse edge")
    w = weight[active]
    x = points[active]
    mean = np.average(x, axis=0, weights=w)
    delta = x - mean
    spectrum, vec = np.linalg.eigh((delta.T * w) @ delta / w.sum())
    if spectrum[0] > 2.5 or spectrum[1] < 160.0:
        raise ValueError("Unreliable edge fit")
    normal = vec[:, 0]
    return np.append(normal, -normal @ mean)


def estimate(image):
    """One frame in, one inverse sampling map out. Fall back to identity on failure."""
    if image.shape != (SIZE, SIZE, 3) or image.dtype != np.uint8:
        raise ValueError("Expected one 224 x 224 uint8 RGB frame")
    r, g, b = np.moveaxis(image, -1, 0)
    y, x = np.nonzero((r == g) & (g == b) & (r >= 200) & (r <= 250))
    if len(x) < 220:
        return np.eye(3), False
    points = np.stack((x, y), 1).astype(float)
    weight = 255.0 - r[y, x]
    initial = points[(points @ SIGNS.T).argmax(axis=0)]
    try:
        edges = np.array(
            [border_line(points, weight, initial[i], initial[(i + 1) % 4]) for i in range(4)]
        )
        corners = np.cross(np.roll(edges, 1, axis=0), edges)
        if np.any(np.abs(corners[:, 2]) < 0.3):
            raise ValueError("Unstable corner")
        pixel = corners[:, :2] / corners[:, 2:]
        if np.linalg.norm(initial - pixel, axis=1).max() > 7 or not np.isfinite(pixel).all():
            raise ValueError("Corner failed residual check")
        matrix = homography(NOMINAL, 2 * (pixel + 0.5) / SIZE - 1)
        if not np.isfinite(matrix).all() or (SIGNS @ matrix[2, :2] + 1).min() < 0.5:
            raise ValueError("Invalid projective depth")
        return matrix, True
    except (ValueError, np.linalg.LinAlgError):
        return np.eye(3), False


def grid_for(matrices, device):
    """Use normalized pixel centers, consistent with align_corners=False."""
    coords = 2 * (np.arange(SIZE) + 0.5) / SIZE - 1
    square = np.stack(np.meshgrid(coords, coords), axis=2)
    grid = np.stack([project(h, square) for h in matrices]).astype(np.float32)
    return torch.as_tensor(grid, device=device)


def rectify(rgb, grid):
    x = rgb.permute(0, 3, 1, 2).float()
    pixels = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return pixels.permute(0, 2, 3, 1).round().clamp(0, 255).to(torch.uint8).contiguous()


class Board:
    """Recover a separate table frame from each goal and reuse it until reset."""

    def __init__(self, goals):
        results = [estimate(im) for im in goals.cpu().numpy()]
        self.matrices = np.stack([x[0] for x in results])
        self.ok = np.array([x[1] for x in results])
        self.grid = grid_for(self.matrices, goals.device)

    def __call__(self, images):
        return rectify(images, self.grid)
