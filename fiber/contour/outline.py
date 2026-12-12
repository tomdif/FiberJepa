"""Fit a pair of joined rectangles to *one* aligned goal image.

No catalogue of dimensions or task metadata. The four 90-degree rotations
share the same resampled image. Coordinates refer to 224x224 pixel centres.
"""

import cv2
import numpy as np


def segment(image):
    red = image[..., 0].astype(np.int16)
    blue = image[..., 2].astype(np.int16)
    chroma = blue - red
    return ((chroma > 17) & (chroma < 66) & (red < 190) & (blue < 228)).astype(np.uint8)


def orientation(contour):
    # The strong, long edges vote together modulo a right angle.
    poly = cv2.approxPolyDP(contour, 1.5, True).reshape(-1, 2)
    d = poly - np.roll(poly, 1, axis=0)
    sides = d[:, 0] + 1j * d[:, 1]
    weights = abs(sides) ** 2
    return np.angle(np.sum(weights * np.exp(4j * np.angle(sides)))) / 4


def cut(patch):
    # For each horizontal split, estimate two constant row profiles.
    # Integrating their squared norms gives the least-squares split.
    row = patch.sum(1)
    valid = np.flatnonzero(row > 4)
    if not len(valid) or valid[-1] - valid[0] < 12:
        return None
    lo, hi = int(valid[0]), int(valid[-1]) + 1
    q = patch[lo:hi]
    s = q.cumsum(0)
    n = len(s)
    starts = np.arange(5, n - 4)
    first = s[starts - 1] / starts[:, None]
    second = (s[-1] - s[starts - 1]) / (n - starts[:, None])
    energy = (first**2).sum(1) * starts + (second**2).sum(1) * (n - starts)
    idx = int(energy.argmax())
    a, b = first[idx], second[idx]
    # Name the wider segment first, breaking a redundant half-turn.
    if a.sum() <= b.sum():
        return None
    k = lo + int(starts[idx])
    spans = []
    for profile in (a, b):
        edge = np.flatnonzero(profile > 0.5)
        if not len(edge):
            return None
        left, right = edge[0], edge[-1] + 1
        if right - left < 5:
            return None
        mid = (left + right) // 2
        # Integrate fractional boundary pixels, ignoring the join row.
        sub = patch[lo + 1 : k - 1] if profile is a else patch[k + 1 : hi - 1]
        l = mid - sub[:, :mid].sum(1).mean() - 0.5
        r = mid + sub[:, mid:].sum(1).mean() - 0.5
        spans.append((l, r))
    xs = np.arange(patch.shape[1])
    top, bottom = [np.clip(np.minimum(xs - l, r - xs) + 0.5, 0, 1) for l, r in spans]
    mid_top = top > 0.95
    mid_bottom = bottom > 0.95
    if not mid_top.any() or not mid_bottom.any():
        return None
    y1 = (lo + k) // 2
    y2 = (hi + k) // 2
    upper = y1 - patch[:y1, mid_top].sum(0).mean() - 0.5
    lower = y2 + patch[y2:, mid_bottom].sum(0).mean() - 0.5
    delta = top - bottom
    if delta @ delta < 2:
        return None
    boundary = y1 + (patch[y1:y2] - bottom).sum(0) @ delta / (delta @ delta) - 0.5
    boundary = np.clip(boundary, k - 1.5, k + 0.5)
    ys = np.arange(patch.shape[0])
    data = []
    fit = np.zeros_like(patch)
    for (l, r), (u, v), x in zip(
        spans, ((upper, boundary), (boundary, lower)), (top, bottom), strict=True
    ):
        data.append(((l + r) / 2, (u + v) / 2, (r - l) / 2, (v - u) / 2))
        fit += np.clip(np.minimum(ys - u, v - ys) + 0.5, 0, 1)[:, None] * x
    return np.square(fit - patch).sum(), np.array(data)


def fit(mask):
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        raise ValueError("No object found in the goal image")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 1.0:
        raise ValueError("Empty goal silhouette")
    theta = orientation(contour)
    mass = cv2.moments(contour)
    cx, cy = (mass[k] / mass["m00"] for k in ("m10", "m01"))
    m = cv2.getRotationMatrix2D((cx, cy), np.degrees(theta), 1)
    m[:, 2] += [51.5 - cx, 51.5 - cy]
    p = cv2.warpAffine(mask.astype(np.float32), m, (104, 104))
    best = np.inf
    for i in range(4):
        answer = cut(np.rot90(p, i))
        if answer is not None and answer[0] < best:
            best, boxes = answer
            angle = theta + i * np.pi / 2
    if not np.isfinite(best):
        raise ValueError("No connected two-piece silhouette could be fitted")
    boxes[:, :2] -= np.average(boxes[:, :2], axis=0, weights=boxes[:, 2:].prod(1))
    return np.array([np.cos(angle), np.sin(angle), *boxes.ravel(), best], dtype=np.float32)


def read(images):
    return np.stack([fit(mask) for mask in segment(images)])
