"""Alignment of a floor-color descriptor to observed body motion.

The OGBench pixel task embeds a gradient in the floor. A robust local affine
fit extrapolates the visible surface color to image center in spite of occlusion.
A subsequent self-calibration uses *differences* and velocity integrals.
"""

from pathlib import Path

import numpy as np
import torch

ROOT = Path("data/hjepa")


class Floor:
    def __init__(self, device="cpu", radius=24):
        y, x = torch.meshgrid(
            *[torch.arange(-radius, radius, device=device) + 0.5] * 2, indexing="ij"
        )
        self.x = torch.stack((torch.ones_like(x), x / radius, y / radius), -1).reshape(-1, 3)
        self.crop = slice(32 - radius, 32 + radius)
        self.prior = torch.eye(3, device=device) * 1.0e-4

    def __call__(self, rgb):
        c = rgb[:, self.crop, self.crop].flatten(1, 2).float()
        r, g, b = c.unbind(-1)
        # Unshadowed pixels in the constant-blue plane of the training floor.
        m = ((b > 181) & (b < 193) & (r > 20) & (g > 20)).float()
        y = c[..., :2] / b.clamp(min=1).unsqueeze(-1)
        x = self.x[None].expand(len(c), -1, -1)
        w = m
        for j in range(3):
            xt = (x * w.unsqueeze(-1)).transpose(1, 2)
            coef = torch.linalg.solve(xt @ x + self.prior, xt @ y)
            if j < 2:
                err = (x @ coef - y).square().sum(-1)
                w = m / (1 + err / (0.03 if j == 0 else 0.012) ** 2)
        return coef[:, 0]


def motion_integral(vel):
    # Units are chosen so an integrated velocity of 1 for ten controls
    # means one unit of motion. Differences cancel the episode offset.
    v = vel[:, :2].astype(np.float64)
    return np.vstack([np.zeros((1, 2)), np.cumsum((v[1:] + v[:-1]) * 0.05, 0)])


def calibrate(c, vel, lengths, stride=5):
    v = motion_integral(vel)
    assert len(np.unique(lengths)) == 1 and len(v) == int(lengths.sum())
    t = np.arange(len(c)) * stride
    # Robustly fit the correspondence across multiple lags. No global XY.
    dx, dy = [], []
    for k in (3, 8, 16):
        ok = (t[:-k] % lengths[0] + k * stride) < lengths[0]
        dx.append((c[k:] - c[:-k])[ok][::8])
        dy.append((v[t[k:]] - v[t[:-k]])[ok][::8])
    x, y = np.vstack(dx).astype(float), np.vstack(dy)
    w = np.ones((len(y), 1))
    for _ in range(6):
        xw = (x * w).T
        beta = np.linalg.solve(xw @ x, xw @ y)
        distance = np.linalg.norm(x @ beta - y, axis=1, keepdims=True)
        w = 1 / (1 + (distance / 0.3) ** 2)
    print("calibration", beta, "median residual", np.median(distance), flush=True)
    return np.asarray(beta, dtype=np.float32)


def make_cache(device="cuda", bs=2048):
    import time

    start = time.monotonic()
    obs = Floor(device)
    for split in ("train", "val"):
        path = ROOT / f"ant_{split}"
        rgb = np.load(path / "rgb5.npy", mmap_mode="c")
        c = []
        for i in range(0, len(rgb), bs):
            c.append(obs(torch.as_tensor(rgb[i : i + bs], device=device)).cpu().numpy())
            if i % (bs * 100) == 0:
                print(split, i, "elapsed", time.monotonic() - start, flush=True)
        c = np.concatenate(c)
        np.save(path / "floor.npy", c)
        if split == "train":
            b = calibrate(c, np.load(path / "vel.npy", mmap_mode="r"), np.load(path / "ep_len.npy"))
            np.save(ROOT / "ant_calibration.npy", b)
        q = (c - 0.7) @ b
        np.save(path / "visual.npy", q)
        print(split, np.percentile(q, [0, 5, 50, 95, 100], axis=0), flush=True)


if __name__ == "__main__":
    make_cache()
