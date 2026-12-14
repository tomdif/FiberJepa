"""Estimate colored block poses from calibrated top faces and visible side panels.

Each possible support height defines a different plane of agreement between
camera views. The estimator has no simulator handle, goal or task input.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from . import cameras as cam

# Per-color medians measured on overhead faces of flat development scenes.
# Native eight and the extension have different paint sets.
SWATCHES = {
    8: [
        [191, 53, 67],
        [71, 111, 182],
        [201, 139, 43],
        [13, 149, 43],
        [122, 57, 164],
        [153, 193, 10],
        [164, 57, 123],
        [102, 102, 102],
    ],
    16: [
        [160, 42, 42],
        [41, 81, 170],
        [190, 111, 31],
        [40, 142, 60],
        [121, 51, 157],
        [184, 164, 31],
        [172, 52, 132],
        [105, 111, 117],
        [22, 157, 171],
        [25, 104, 104],
        [191, 91, 91],
        [156, 128, 25],
        [65, 57, 151],
        [117, 173, 42],
        [144, 76, 45],
        [65, 85, 111],
    ],
}
HEIGHTS = np.array([0.04, 0.08, 0.12])


@lru_cache
def palette(n):
    if n not in (8, 12, 16):
        raise ValueError("Expected a native eight or a calibrated extension")
    # Approximate a white highlight plus the measured paint response.
    rgb = np.asarray(SWATCHES[8 if n == 8 else 16][:n], np.float32)
    bins = 64
    pts = np.mgrid[:bins, :bins, :bins].reshape(3, -1).T.astype(np.float32) * 4 + 1.5
    best = np.full(len(pts), 180, np.float32)
    roof = np.zeros(len(pts), np.uint8)
    for j, v in enumerate(rgb):
        delta = pts - v
        white = delta.mean(1).clip(-6, 37)
        err = np.square(delta - white[:, None]).sum(1) + 0.025 * white**2
        mask = err < best
        roof[mask] = j + 1
        best[mask] = err[mask]
    # Sides get less light, with intensity varying with angle.
    bins = 96
    pts = np.mgrid[:bins, :bins, :bins].reshape(3, -1).T.astype(np.float32)
    best = np.full(len(pts), 8.0, np.float32)
    face = np.zeros(len(pts), np.uint8)
    for j, v in enumerate(rgb):
        w = v - 1.5
        level = ((pts * w).sum(1) / np.square(w).sum()).clip(0.055, 0.45)
        err = np.square(pts - level[:, None] * w).sum(1)
        mask = err < best
        face[mask] = j + 1
        best[mask] = err[mask]
    return roof.reshape((64,) * 3), face.reshape((96,) * 3)


def classify(images, n):
    roofs, faces = palette(n)

    def color(x):
        r, g, b = cv2.split(x)
        return roofs[r >> 2, g >> 2, b >> 2]

    return np.stack([color(x) for x in images]), faces


def components(frame, n):
    # Split touching colours by processing each class on its own.
    for j in range(n):
        mask = cv2.inRange(frame, j + 1, j + 1)
        polygons, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for points in polygons:
            area = cv2.contourArea(points)
            if area < 30 or area > 1700:
                continue
            yield j, points[:, 0], area


def top_candidates(images, n):
    if images.shape != (len(cam.ANGLES), cam.SIDE, cam.SIDE, 3) or images.dtype != np.uint8:
        raise ValueError("Expected all calibrated RGB views")
    roofs, sides = classify(images, n)
    results = [[] for _ in range(n)]
    for i, frame in enumerate(roofs):
        for j, contour, area in components(frame, n):
            uv = contour.astype(float)
            if len(uv) < 3:
                continue
            coords = cam.backproject(i, uv, HEIGHTS)
            for level, xy in enumerate(coords):
                pts = xy.astype(np.float32)
                (a, b), (w, h), ang = cv2.minAreaRect(pts)
                short, long = sorted((w, h))
                if not (
                    0.155 < a < 0.695 and abs(b) < 0.42 and 0.005 < short and 0.021 < long < 0.048
                ):
                    continue
                size = np.array([short, long]) * 1000
                fill = cv2.contourArea(pts) / max(w * h, 1e-9)
                confidence = fill * np.exp(-0.5 * (((size - 39.4) / [6.0, 3.5]) ** 2).sum())
                if confidence < 0.012:
                    continue
                results[j].append((a, b, level, np.deg2rad(ang), confidence, i))
    return results, roofs, sides


def top(group):
    """Robustly match a colored square across views at one possible height."""
    a = np.asarray(group)
    if not len(a):
        return np.zeros(5)
    xy = a[:, :2]
    level = a[:, 2]
    quality = a[:, 4]
    sep = np.sum((xy[:, None] - xy[None]) ** 2, -1)
    same = level[:, None] == level[None]
    allowed = (a[:, None, 5] != a[None, :, 5]) | np.eye(len(a), dtype=bool)
    votes = np.exp(-sep / (2 * 0.005**2)) * same * allowed * quality[None]
    score = votes.sum(1) * (0.9 + 0.1 * quality)
    j = int(score.argmax())
    w = votes[j] * quality**2
    w /= max(w.sum(), 1e-20)
    xy = w @ xy
    angle = np.angle(w @ np.exp(4j * a[:, 3])) * 0.25
    return np.array([*xy, 0.02 + 0.04 * level[j], angle, score[j]])


def exposed(xyz):
    delta = xyz[:, None] - xyz[None]
    return ~((np.linalg.norm(delta[:, :, :2], axis=2) < 0.038) & (delta[:, :, 2] < -0.023)).any(1)


def supports(images, n, tops, sides, memory=None):
    """Assign a distinct color to each hidden support using its visible sides."""
    from scipy.optimize import linear_sum_assignment

    missing = set(range(n))
    sites = []
    accepted = []
    out = tops.copy()
    for j in (-tops[:, 4]).argsort(kind="stable"):
        if tops[j, 4] <= 0:
            continue
        layers = int(round(tops[j, 2] / 0.04 - 0.5))
        if len(accepted) + len(sites) + layers >= n:
            continue
        if any(np.linalg.norm(tops[j, :2] - tops[k, :2]) < 0.032 for k in accepted):
            continue
        missing.remove(j)
        accepted.append(j)
        sites.extend([(*tops[j, :2], 0.02 + 0.04 * k) for k in range(layers)])
        if len(sites) == len(missing):
            break
    if not missing:
        return out
    ids = np.array(sorted(missing))
    out[ids] = 0
    out[ids, :3] = [0.425, 0, 0.02]
    if memory is not None:
        out[ids, :4] = memory[ids, :4]
    if sites:
        points = np.asarray(sites)
        projections = np.rint(cam.project(points)).astype(int)
        profiles = np.zeros((len(sites), n))
        # Count dark side evidence near the projection, in a 43x43 square.
        offsets = np.mgrid[-21:22, -21:22].reshape(2, -1)
        weight = np.exp(-np.sum(offsets**2, 0) / (2 * 11.0**2))
        for pixels, px in zip(images, projections, strict=True):
            uv = (px[:, :, None] + offsets[None]).clip(0, cam.SIDE - 1)
            rgb = pixels[uv[:, 1], uv[:, 0]]
            a, b, c = np.minimum(rgb, 95).transpose(2, 0, 1)
            labels = sides[a, b, c]
            labels[(rgb.max(-1) >= 96)] = 0
            for k, vals in enumerate(labels):
                profiles[k] += np.bincount(vals, weight, minlength=n + 1)[1:]
        score = np.sqrt(profiles[:, ids])
        if memory is not None:
            dist = np.linalg.norm(points[:, None] - memory[ids, :3], axis=2)
            score += 14 * np.exp(-0.5 * (dist / 0.02) ** 2)
        row, col = linear_sum_assignment(-score)
        js = ids[col]
        out[js, :3] = points[row]
        out[js, 4] = -score[row, col]
        if memory is not None:
            # A known lower block need not be centred under its load.
            known = np.linalg.norm(points[row] - memory[js, :3], axis=1) < 0.02
            out[js[known], :4] = memory[js[known], :4]
    return out


def detect(images, n, memory=None):
    candidates, _, sides = top_candidates(images, n)
    tops = np.stack([top(vals) for vals in candidates])
    return supports(images, n, tops, sides, memory)
