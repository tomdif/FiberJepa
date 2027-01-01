"""Encode simulated contact clips into RGB moments and a swept distance field.
No scene names, geometry metadata, labels or simulator observations are used.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_contact_core import regions
from .omni_v12_contact_impulse import locate, pack, vector
from .omni_v12_cycle import read
from .omni_v12_inertia_data import CACHE, COUNT, OUT, SHARDS


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def moments(x, k):
    y, q = np.nonzero(x == k)
    if len(q) < 55:
        return None
    c = np.array([q.mean(), y.mean()])
    v = (q - c[0]) + 1j * (y - c[1])
    r = abs(v)
    harmonics = np.array([np.mean(v**i) / np.maximum(np.mean(r**i), 0.01) for i in [2, 3, 4]])
    return c, harmonics, float(np.sqrt(np.mean(r * r))), len(v)


def field(im, code, center, radius):
    y, x = np.indices((97, 97))
    px = x - 48 + int(round(center[0]))
    py = y - 48 + int(round(center[1]))
    region = im[py.clip(0, im.shape[0] - 1), px.clip(0, im.shape[1] - 1)].astype(np.int16)
    mask = (np.max(abs(region - vector(code)), axis=-1) < 25).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    def dist(k):
        return cv2.distanceTransform(k, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    v = cv2.GaussianBlur(dist(1 - mask) - dist(mask), (0, 0), 1.25) - radius
    dy, dx = np.gradient(v)
    return np.stack([v, dx, dy])


class View:
    def __init__(self, start, goal):
        self.ok = False
        r = regions(start, goal)
        if r is None:
            return
        a, b = r
        self.agent, self.body = a[1], b[1]
        x = moments(pack(start), self.body)
        y = moments(pack(goal), self.body)
        if x is None or y is None:
            return
        self.c, self.power, self.rg, self.mass = x
        best = np.minimum(abs(x[1]), abs(y[1])).argmax()
        self.order = int(best + 2)
        self.previous = np.r_[a[3], self.c, 0.0]
        self.goal = np.r_[a[4], y[0], self.angle(y[1], 0.0)]
        self.template = field(start, self.body, self.c, 6.1)
        self.ok = True

    def angle(self, powers, prev):
        i = self.order - 2
        a = np.angle(powers[i] * np.conjugate(self.power[i]))
        return prev + wrap(a - self.order * prev) / self.order

    def sense(self, x):
        pixels = pack(x)
        tip = locate(pixels, self.agent)
        b = moments(pixels, self.body)
        if b is None:
            return None
        if tip is None:
            tip = self.previous[:2]
        z = np.r_[tip, b[0], self.angle(b[1], self.previous[4])]
        self.previous = z
        return z


def run(j):
    cv2.setNumThreads(1)
    inputs = {}
    records = []
    for start in range(0, COUNT, 32):
        f = f"part_{j}_{start:03}"
        receipt = OUT / f"data/{f}.json"
        assert read(receipt)["archive"] == file_digest(CACHE / f"{f}.npz")
        inputs[f] = file_digest(receipt)
        with np.load(CACHE / f"{f}.npz") as z:
            for x, a in zip(z["images"], z["commands"], strict=True):
                view = View(x[0], x[-1])
                if not view.ok:
                    continue
                pos = [view.previous] + [view.sense(im) for im in x[1:]]
                if any(q is None for q in pos):
                    continue
                z0 = np.stack(pos)
                if np.max(np.linalg.norm(np.diff(z0[:, :2], axis=0), axis=1)) > 36:
                    continue
                records.append((z0, view.template, a, view.rg, view.order))
        if start % 160 == 0:
            print(j, start, len(records), flush=True)
    data = {
        k: np.stack(v).astype(np.float32)
        for k, v in zip(["z", "maps", "a", "rg", "order"], zip(*records), strict=True)
    }
    path = CACHE / f"views_{j}.npz"
    np.savez_compressed(path, **data)
    print("saved", j, len(records), np.unique(data["order"], return_counts=True), flush=True)
    save_json(
        OUT / f"views_{j}.json",
        dict(
            source=file_digest(Path(__file__)), archive=file_digest(path), count=len(records), inputs=inputs
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", type=int, choices=range(SHARDS), required=True)
    run(p.parse_args().part)
