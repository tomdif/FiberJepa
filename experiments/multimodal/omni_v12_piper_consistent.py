"""PiPER simulation. Interpolate only within a compatible motor family.
Everything used at inference comes from one RGB and a library of replay
RGBs and commands. No depth, camera matrices, task IDs or state.
"""

import numpy as np

from .omni_v12_piper_phase import align, anchors, convex
from .omni_v12_piper_replay import Replay, candidates, describe


def silhouette(im, bg):
    # RGB shadows are dimmer, but approximately preserve the table hue.
    delta = np.max(np.abs(im.astype(np.int16) - bg), axis=2)
    ys, xs = np.nonzero(delta > 18)
    pix = im[ys, xs].astype(float)
    ground = bg[ys, xs].astype(float)
    scale = np.sum(pix * ground, 1) / np.maximum(np.sum(ground * ground, 1), 1.0)
    chroma = np.linalg.norm(pix - scale[:, None] * ground, axis=1)
    keep = (chroma > 10.0) | (scale < 0.30) | (scale > 0.84)
    if keep.sum() > 40:
        ys, xs, pix = ys[keep], xs[keep], pix[keep]
    if len(ys) < 15:
        return np.zeros(18)
    top, base = np.percentile(ys, [1, 99])
    left, right = np.percentile(xs, [2, 98])
    topx = np.median(xs[ys <= top + 13])
    mid = np.array([xs.mean(), ys.mean()])
    height = max(base - top, 1.0)
    width = max(right - left, 1.0)
    v = (xs - mid[0]) + 1j * (ys - mid[1])
    axis = np.mean(v**2) / (np.mean(abs(v) ** 2) + 1e-5)
    return np.r_[
        mid,
        topx,
        top,
        width,
        height,
        np.sqrt(len(xs)),
        axis.real,
        axis.imag,
        pix.mean(0),
        pix.std(0),
        np.percentile(pix, 80, axis=0),
    ]


def motor(a):
    p = anchors(a)
    return a[p[[1, 3]], :]


def families(records):
    # Normalize by typical differences in reach, while retaining changes
    # of wrist direction. The gripper separates left and right modes.
    q = np.stack(records).copy()
    q[:, :, [6, 13]] *= 12
    return q.reshape(len(q), -1)


class Compatible(Replay):
    def __init__(self, root):
        super().__init__(root)
        self.shape = []
        for n in self.ids:
            with np.load(root / f"replay/{n}.npz") as f:
                self.shape.append(silhouette(f["initial"], self.bg))
        self.shape = np.stack(self.shape)
        self.q = families([motor(a) for a in self.actions])
        self.scale = np.array([23, 25, 40, 30, 18, 24, 20, 0.34, 0.34, 35, 35, 35, 32, 32, 32, 52, 52, 52])

    def choose(self, z, s, method):
        nearest, _, _, _ = candidates(z, self.z)
        d = np.linalg.norm((self.shape - s) / self.scale, axis=1)
        index = nearest if method == "family" else d.argsort()
        # A local mode vote avoids selecting a single outlying motor strategy.
        pool = index[:13]
        gap = np.linalg.norm(self.q[pool, None] - self.q[pool], axis=2)
        total = np.exp(-(gap**2) / 0.8) @ np.exp(-np.arange(len(pool)) * 0.35)
        anchor = pool[np.argmax(total - 0.15 * np.arange(len(pool)))]
        if method == "crisp":
            anchor = index[0]
        dist = np.linalg.norm(self.q - self.q[anchor], axis=1)
        active = index[dist[index] < 0.78][:10]
        if method == "family":
            coords = (self.z[active, :2] - z[:2]) / 22
        else:
            a = self.shape[active]
            coords = np.c_[(a[:, :2] - s[:2]) / 20, (a[:, 2:4] - s[2:4]) / 40, (a[:, 4:6] - s[4:6]) / 50]
        w = convex(coords, np.zeros(coords.shape[1]))
        use = w > 0.01
        w = w[use]
        w /= w.sum()
        return active[use], w

    def act(self, im, mode):
        if mode in ["nearest", "phase"]:
            return super().act(im, mode)
        z = describe(im, self.bg)
        s = silhouette(im, self.bg)
        idx, w = self.choose(z, s, mode)
        return align([self.actions[j] for j in idx], w, True)
