"""Unordered, movable object estimates in a cluttered monocular scene.

Pose supervision is offline only. An object can be on the work surface, on
another object, or partly hidden by another. Evaluate plausible assignments
of the visible crops to height levels as a joint discrete inference problem.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import torch

from .large import unproject
from .vision import Reader


def masks(im, count):
    """Color gating in the front camera. The gray block overlaps the arm palette."""
    r, g, b = cv2.split(im[121:])
    sub = cv2.subtract

    def ge(x, n):
        return cv2.inRange(x, n, 255)

    def le(x, n):
        return cv2.inRange(x, 0, n)

    rg, gb, br = sub(r, g), sub(g, b), sub(b, r)
    bg, rb, gr = sub(b, g), sub(r, b), sub(g, r)
    red = ge(rg, 33) & ge(rb, 26) & le(bg, 32) & ge(bg, 3)
    blue = ge(br, 42) & ge(bg, 28) & ge(gr, 13) & le(r, 121)
    orange = ge(gb, 30) & ge(rg, 17) & ge(r, 69)
    green = ge(gr, 40) & ge(gb, 24) & ge(br, 7)
    out = [red, blue, orange, green]
    if count == 8:
        purple = ge(br, 11) & ge(rg, 20) & ge(bg, 31)
        yellow = ge(gr, 10) & ge(rb, 50) & ge(gb, 60)
        magenta = ge(rb, 12) & ge(bg, 31) & ge(rg, 46)
        gray = le(cv2.absdiff(r, g), 2) & le(cv2.absdiff(g, b), 2) & ge(g, 36) & le(g, 191)
        gray[:14] = 0
        out.extend([purple, yellow, magenta, gray])
    return out


def extract(im, count):
    obj = masks(im, count)
    crops = []
    centers = []
    for j, mask in enumerate(obj):
        nb, labels, stat, xy = cv2.connectedComponentsWithStats(mask, 8)
        if nb <= 1:
            u, v = 112, 54
        else:
            ar = stat[1:, cv2.CC_STAT_AREA]
            side = stat[1:, 2:4].astype(float)
            # Reject large monochrome components on the manipulator.
            score = ar.clip(max=200) * np.where(xy[1:, 1] > 22, 1.0, 0.29)
            score *= np.minimum(1.0, 18 / side.max(1)) ** 2
            score *= np.minimum(1.0, side.min(1) / 4.0)
            u, v = np.rint(xy[1 + score.argmax()]).astype(int)
        centers.append((u, v + 121))
        if u < 16 or u > 208 or v > 87 or v < 16:
            crop = np.pad(im, ((16, 16), (16, 16), (0, 0)))[v + 121 : v + 153, u : u + 32]
            m = np.pad(mask, 16)[v : v + 32, u : u + 32]
        else:
            crop = im[v + 105 : v + 137, u - 16 : u + 16]
            m = mask[v - 16 : v + 16, u - 16 : u + 16]
        crops.append(np.concatenate([crop, m[..., None]], -1))
    return np.stack(crops), np.array(centers, np.float32)


def solve_layers(uv, p, misses=(), prior=None):
    """Prune impossible support chains before evaluating their joint likelihood."""
    n = len(p)
    depth = min(n, 4)
    c = np.stack([unproject(uv, np.full(n, 0.02 + 0.04 * j)) for j in range(depth)])
    energy = -np.log(p[:, :depth].T + 0.005)
    energy += 0.45 * (
        -np.log(np.vstack([p[:, 0], np.tile(p[:, 1:4].sum(1), (depth - 1, 1))]) + 0.03)
    )
    energy += (np.maximum(0, abs(c[:, :, 0] - 0.425) - 0.137) / 0.018) ** 2
    for j, empty in misses:
        energy[:, j] += 4.5 * np.exp(-np.square((c[:, j] - empty) / 0.019).sum(1))
    if prior is not None:
        # Re-observed, previously tracked blocks can be strong depth cues.
        for i, x, weight in prior:
            energy[:, i] -= weight * np.exp(-0.5 * np.square((c[:, i] - x) / 0.018).sum(1))
    ok = np.ones((depth, n), bool)
    for h in range(1, depth):
        dist = np.linalg.norm(c[h, :, None, :2] - c[h - 1, None, :, :2], axis=-1)
        ok[h] = ((dist < 0.053) & ok[h - 1][None, :] & (~np.eye(n, dtype=bool))).any(1)
        ok[h] &= (c[h, :, 0] > 0.26) & (c[h, :, 0] < 0.59)
    levels = np.array(list(itertools.product(*(np.flatnonzero(v) for v in ok.T))), int)
    score = energy[levels, np.arange(n)].sum(-1)
    pts = c[levels, np.arange(n)]
    dist = np.linalg.norm(pts[:, :, None, :2] - pts[:, None, :, :2], axis=-1)
    delta = levels[:, :, None] - levels[:, None, :]
    same = (delta == 0) & (~np.eye(n, dtype=bool)[None])
    score += 0.5 * (np.maximum(0.037 - dist, 0) ** 2 * same).sum((1, 2)) / 0.004**2
    gap = np.where(delta == 1, dist, 0.25).min(-1)
    score += (
        ((gap / 0.022) ** 2 + 8 * (np.maximum(0, gap - 0.023) / 0.02) ** 2) * (levels != 0)
    ).sum(1)
    return pts[np.argmin(score)].copy()


class SceneReader(Reader):
    @torch.no_grad()
    def pose(self, im):
        crop, uv = extract(im, self.count)
        out = self.net(torch.from_numpy(crop), torch.from_numpy(uv))
        p = out[:, 5:].softmax(-1).numpy()
        out = out.numpy()
        uv += out[:, :2]
        yaw = np.arctan2(out[:, 3], out[:, 2]) * 0.25
        std = np.exp(out[:, 4])
        return uv, yaw, p, std

    def decode(self, im, misses=()):
        uv, yaw, p, std = self.pose(im)
        return solve_layers(uv, p, misses), yaw, std, p


def large_policy(count, seed, mode, rounds):
    from ..evaluate import sha
    from .large import register
    from .policy import ObjectFiber

    register()
    p = ObjectFiber(count, seed, mode, rounds)
    vision = f"models/dense_{seed}.pt"
    p.reader = SceneReader(vision, count)
    p.meta.update(vision_sha=sha(vision), model="ObjectFiber-Clutter", camera_pullback=0.1)
    return p
