"""Fit object tokens from a single RGB camera.

The cropper uses chromaticity. A network reads the visible object and local
context to estimate the projected center, support level and 4-fold yaw.
Labels for fitting the chart come from the public offline play trajectories.
At runtime only the raw RGB array and the static camera calibration are used.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# The fixed front camera after JEPA4R's 5 degree pitch. Convert between
# meters in camera/world coordinates and pixels at 224 x 224.
FOCAL = 112 / np.tan(np.pi / 8)
PITCH = np.deg2rad(14.993)
CP, SP = np.cos(PITCH), np.sin(PITCH)


def project(p):
    x, y, z = np.moveaxis(p, -1, 0)
    dx, dz = 1.287 - x, 0.509 - z
    depth = CP * dx + SP * dz
    return np.stack([111.5 + FOCAL * y / depth, 111.5 + FOCAL * (CP * dz - SP * dx) / depth], -1)


def unproject(uv, z):
    u, v = np.moveaxis((uv - 111.5) / FOCAL, -1, 0)
    t = (0.509 - z) / (SP + CP * v)
    return np.stack([1.287 - t * (CP - SP * v), t * u, z], -1)


def masks(im, count):
    # Separate red, blue, orange and green. Omit the blue robot joints
    # above the workspace. Use component shape to reject shadow fragments.
    r, g, b = cv2.split(im)
    rg = cv2.subtract(r, g)
    br = cv2.subtract(b, r)
    gb = cv2.subtract(g, b)
    bg = cv2.subtract(b, g)

    def ge(x, n):
        return cv2.inRange(x, n, 255)

    red = ge(rg, 38) & ge(cv2.subtract(r, b), 29) & (b > g).astype(np.uint8) * 255
    blue = ge(br, 42) & ge(bg, 28) & ge(cv2.subtract(g, r), 13) & (cv2.inRange(r, 0, 123))
    orange = ge(gb, 34) & ge(rg, 21) & ge(r, 89)
    out = [red, blue, orange]
    if count == 4:
        out.append(ge(cv2.subtract(g, r), 44) & ge(gb, 31))
    return out[:count]


def extract(im, count):
    # Each object can move independently. Keep crop coordinates separate
    # from image statistics, for metric-calibrated localization.
    obj = masks(im, count)
    crops = []
    centers = []
    for j, binary in enumerate(obj):
        binary[:125] = 0
        nb, labels, stat, xy = cv2.connectedComponentsWithStats(binary, 8)
        if nb <= 1:
            ctr = np.array([112, 175], np.float32)
        else:
            ar = stat[1:, cv2.CC_STAT_AREA]
            score = ar * np.where(xy[1:, 1] > 149, 0.99, 0.48)
            ctr = xy[1 + score.argmax()]
        u, v = np.rint(ctr).astype(int)
        centers.append((u, v))
        # Rows near borders occur when a cube falls off the work surface.
        if u < 16 or u > 208 or v > 208 or v < 16:
            pic = np.pad(im, ((16, 16), (16, 16), (0, 0)))[v : v + 32, u : u + 32]
            m = np.pad(binary, 16)[v : v + 32, u : u + 32]
        else:
            pic = im[v - 16 : v + 16, u - 16 : u + 16]
            m = binary[v - 16 : v + 16, u - 16 : u + 16]
        crops.append(np.concatenate([pic, m[..., None]], -1))
    return np.stack(crops), np.array(centers, np.float32)


def layer(i, o, s):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class PoseChart(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        self.cfg = dict(w=w)
        self.model = nn.Sequential(
            layer(4, w, 1), layer(w, w, 2), layer(w, 64, 1), layer(64, 64, 2), layer(64, 96, 2)
        )
        self.head = nn.Sequential(
            nn.Linear(96 * 4 * 4 + 2, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, 10),
        )

    def forward(self, crops, uv):
        x = (crops.permute(0, 3, 1, 2).float() - 80.0) / 100.0
        q = self.model(x).permute(0, 2, 3, 1).flatten(1)
        feat = torch.cat([q, (uv - uv.new_tensor([111.5, 183.0])) * 0.025], 1)
        return self.head(feat).float()

    def loss(self, crops, uv, xy4, support):
        x = self(crops, uv)
        valid = (support != 4).float()
        err = (x[:, :2] - xy4[:, :2]).abs()
        scale = x[:, 4:5].clamp(-3, 2)
        reg = (err * torch.exp(-scale) + scale).mean(1)
        ang = (x[:, 2:4] - xy4[:, 2:4]).square().sum(1)
        ce = F.cross_entropy(x[:, 5:], support, reduction="none")
        w = (support == 1).float() * 2 + (support == 2).float() * 4 + 1.0
        loss = (w * ((reg * 0.35 + ang) * valid + ce * 0.55)).mean()
        return loss, torch.stack(
            [loss.detach(), (err.mean(1) * valid).mean(), (ang * valid).mean(), ce.mean()]
        )


class Reader:
    def __init__(self, file, count):
        ck = torch.load(file, map_location="cpu", weights_only=True)
        assert ck["step"] == ck["steps"] - 1
        self.net = PoseChart(**ck["config"])
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.count = count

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
        return support_graph(uv, yaw, p, std, misses)


def support_graph(uv, yaw, p, std, misses=()):
    # A resting object is either on the table or supported by another.
    # Evaluate possible joint layer assignments. Center displacement
    # between the layers of a stack is tiny in world coordinates.
    import itertools

    n = len(p)
    best = 1e9
    points = []
    for j in range(n):
        points.append(unproject(uv, np.full(n, 0.02 + 0.04 * j)))
    c = np.stack(points)
    for levels in itertools.product(range(n), repeat=n):
        if not set(range(max(levels) + 1)).issubset(levels):
            continue
        layer = np.array(levels)
        xyz = c[layer, np.arange(n)]
        score = -np.log(p[np.arange(n), layer] + 0.004).sum()
        # A middle cube has a truncated top face. A network can easily
        # confuse two adjacent elevated levels. Favour coherent support
        # chains and treat the table/elevated distinction separately.
        score += 0.55 * (-np.log(np.where(layer == 0, p[:, 0], p[:, 1:4].sum(1)) + 0.03)).sum()
        for j, empty in misses:
            score += 3.5 * np.exp(-np.square((xyz[j] - empty) / 0.018).sum())
        # A single camera makes object height ambiguous. Enforce support.
        for i, h in enumerate(layer):
            dist = np.linalg.norm(xyz[:, :2] - xyz[i, :2], axis=-1)
            same = (layer == h) & (np.arange(n) != i)
            if same.any():
                score += 0.5 * (np.maximum(0.038 - dist[same], 0) ** 2).sum() / 0.004**2
            if h:
                gap = dist[layer == h - 1].min()
                score += (gap / 0.024) ** 2 + 8 * (max(0, gap - 0.023) / 0.02) ** 2
        score += (np.maximum(0, abs(xyz[:, 0] - 0.425) - 0.135) ** 2).sum() / 0.018**2
        if score < best:
            best = score
            ret = xyz.copy()
    return ret, yaw, std, p
