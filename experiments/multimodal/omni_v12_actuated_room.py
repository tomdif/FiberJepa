"""Analytic predictive representation for the FourRoom control experiment.
Fit the image channel and action map jointly. The planner assumes dark barriers
and a disk, but is never told which channel, which door, or the goal position.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read

CACHE = ROOT / "hjepa_v1" / "room_models"
TRAIN = Path("/root/jepa-lab/data/hjepa/fourroom_tp35_d1.h5")


def centroid(x, j):
    r, g, b = cv2.split(x)
    pos, neg = ((r, b), (b, r), (g, r), (r, g), (b, g), (g, b))[j]
    y = cv2.subtract(pos, neg)
    m = cv2.moments(cv2.threshold(y, 72, 255, cv2.THRESH_TOZERO)[1])
    if m["m00"] < 500:
        return np.full(2, np.nan)
    return np.array([m["m10"], m["m01"]]) / m["m00"]


def fit(z, a):
    keep = np.isfinite(z).all(1) & np.isfinite(a).all(1)
    if keep.mean() < 0.8:
        return None
    z, a = z[keep], a[keep]
    b = np.linalg.lstsq(a, z, rcond=None)[0]
    for _ in range(5):
        residual = np.linalg.norm(z - a @ b, axis=1)
        w = np.minimum(1.0, 0.45 / np.maximum(residual, 1e-6))[:, None]
        b = np.linalg.lstsq(w * a, w * z, rcond=None)[0]
    quality = float(
        np.median(np.linalg.norm(z - a @ b, axis=1)) / max(0.5, np.median(np.linalg.norm(z, axis=1)))
    )
    if np.linalg.svd(b, compute_uv=False).min() < 0.2:
        return None
    return dict(B=b.tolist(), error=quality, coverage=float(keep.mean()))


def train(seed):
    import h5py
    import hdf5plugin  # noqa: F401

    path = CACHE / f"{seed}.json"
    if path.exists():
        assert read(path)["source"] == file_digest(Path(__file__))
        return
    rng = np.random.default_rng(seed)
    dz = []
    acts = []
    with h5py.File(TRAIN, "r") as db:
        starts = db["ep_offset"][...]
        ids = rng.choice(len(starts), 96, replace=False)
        for offset in starts[ids]:
            x = db["pixels"][offset : offset + 61 : 5]
            a = db["action"][offset : offset + 60].reshape(-1, 5, 2).sum(1)
            z = np.array([[centroid(frame, j) for j in range(6)] for frame in x])
            dz.extend(np.diff(z, axis=0))
            acts.extend(a)
    fits = [fit(d, np.array(acts)) for d in np.array(dz).transpose(1, 0, 2)]
    best = min((j for j, f in enumerate(fits) if f), key=lambda j: fits[j]["error"])
    print("room", seed, best, fits[best])
    assert fits[best]["error"] < 0.18
    CACHE.mkdir(parents=True, exist_ok=True)
    save_json(
        path,
        dict(
            seed=seed,
            source=file_digest(Path(__file__)),
            fits=fits,
            channel=best,
            episodes=ids.tolist(),
            n=len(acts),
        ),
    )


def topology(x, margin):
    from scipy.sparse import csr_matrix

    dark = (x.max(-1) < 56).astype(np.uint8)
    dark[[0, -1]] = 1
    dark[:, [0, -1]] = 1
    space = cv2.distanceTransform(1 - dark, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    free = space > margin
    idx = np.arange(free.size).reshape(free.shape)
    src = []
    dst = []
    cost = []
    for i, j in [(0, 1), (1, 0), (1, 1), (-1, 1)]:
        nbr = np.roll(idx, (i, j), (0, 1))
        mask = free & free.ravel()[nbr]
        src.append(idx[mask])
        dst.append(nbr[mask])
        cost.append(np.hypot(i, j) * (1 + 2 / np.maximum(space[mask] - margin, 1)))
    graph = csr_matrix(
        (np.concatenate(cost), (np.concatenate(src), np.concatenate(dst))), shape=(idx.size,) * 2
    )
    return graph, free


def route(x, p, g):
    from scipy.sparse.csgraph import dijkstra

    for margin in (5.65, 4.1, 2.75):
        graph, free = topology(x, margin)
        pts = np.flatnonzero(free)
        uv = np.stack(np.unravel_index(pts, free.shape), axis=1)[:, ::-1]
        a, b = [int(pts[np.square(uv - q).sum(1).argmin()]) for q in (p, g)]
        _, prev = dijkstra(graph, indices=b, directed=False, return_predecessors=True)
        if prev[a] < 0 and a != b:
            continue
        path = [a]
        while path[-1] != b:
            path.append(prev[path[-1]])
        xy = np.stack(np.unravel_index(path, free.shape), axis=1)[:, ::-1]
        return np.vstack((xy, g)), free
    return g[None], np.ones(x.shape[:2], bool)


def visible(free, a, b):
    pts = np.linspace(a, b, 1 + int(np.linalg.norm(a - b) * 1.6)).round().astype(int)
    return bool(free[pts[:, 1], pts[:, 0]].all())


class Actuated:
    def __init__(self, model):
        self.channel = model["channel"]
        self.b = np.array(model["fits"][self.channel]["B"])
        self.inverse = np.linalg.inv(self.b)

    def reset(self, goal):
        self.g = centroid(goal, self.channel)
        assert np.isfinite(self.g).all()
        self.path = None
        self.last = None
        self.count = 0

    def decide(self, x):
        p = centroid(x, self.channel)
        if not np.isfinite(p).all():
            if self.last is None:
                return np.zeros((1, 2))
            p = self.last
        if self.path is None or self.count % 18 == 0:
            self.path, self.free = route(x, p, self.g)
        self.count += 1
        i = int(np.square(self.path - p).sum(1).argmin())
        k = min(len(self.path) - 1, i + 26)
        while k > i + 1 and not visible(self.free, p, self.path[k]):
            k -= 1
        u = (self.path[k] - p) @ self.inverse
        u = u / max(1.0, np.abs(u).max())
        self.last = p + u @ self.b
        return np.asarray(u, dtype=np.float32)[None]


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--seed", type=int, required=True)
    cv2.setNumThreads(1)
    train(arg.parse_args().seed)
