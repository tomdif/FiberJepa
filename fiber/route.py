"""Shortest paths over a learned or observed two-dimensional chart."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


class Routes:
    def __init__(self, free, res=1.0, origin=(0.0, 0.0), margin=5.0, penalty=None, sigma=1.0):
        # Keep the largest connected patch of support. The data may have
        # a few isolated measurement errors outside the reachable set.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), 8)
        if n < 2:
            raise ValueError("No navigable pixels")
        mask = labels == 1 + stats[1:, -1].argmax()
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
        self.free = mask
        self.res = res
        self.origin = np.asarray(origin, float)
        shape = mask.shape
        y, x = np.nonzero(mask)
        self.points = np.stack([x, y], -1) * res + self.origin
        self.tree = cKDTree(self.points)
        self.clear = distance * res
        self.ids = -np.ones(shape, dtype=int)
        self.ids[y, x] = np.arange(len(x))
        # Smooth travel cost at small clearance. The optional penalty
        # represents estimated slowdown learned from action responses.
        cost = 1 + 12 * np.exp(-np.square(self.clear / max(margin, 1e-6)))
        if penalty is not None:
            cost += penalty
        self.cost = cost
        source, target, weight = [], [], []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            xx, yy = x + dx, y + dy
            ok = (xx >= 0) & (yy >= 0) & (xx < shape[1]) & (yy < shape[0])
            ok[ok] = mask[yy[ok], xx[ok]]
            src = self.ids[y[ok], x[ok]]
            dst = self.ids[yy[ok], xx[ok]]
            w = (cost[yy[ok], xx[ok]] + cost[y[ok], x[ok]]) * 0.5 * np.hypot(dx, dy) * res
            source.extend([src, dst])
            target.extend([dst, src])
            weight.extend([w, w])
        self.graph = csr_matrix(
            (np.concatenate(weight), (np.concatenate(source), np.concatenate(target))),
            shape=(len(x), len(x)),
        )
        self.cache = {}

    def index(self, q):
        return self.tree.query(np.asarray(q))[1]

    def path(self, q, g):
        s, t = self.index([q, g])
        if t not in self.cache:
            if len(self.cache) > 160:
                self.cache.clear()
            self.cache[t] = dijkstra(self.graph, indices=t, return_predecessors=True)[1]
        prev = self.cache[t]
        ids = [s]
        while s != t:
            s = prev[s]
            if s < 0 or len(ids) > len(prev):
                raise ValueError("Disconnected route")
            ids.append(s)
        return np.concatenate((np.array(q)[None], self.points[ids], np.array(g)[None]))

    def local(self, q, g, length):
        path = self.path(q, g)
        times = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=-1).cumsum()]
        at = min(times[-1], float(length))
        return np.array([np.interp(at, times, p) for p in path.T])


def support(x, res=0.16, extent=18.0, threshold=1.6):
    """Estimate free space from an offline distribution of visual positions."""
    size = round(2 * extent / res)
    bins = np.arange(size + 1) * res - extent - res / 2
    h = np.histogram2d(x[:, 1], x[:, 0], bins=(bins, bins))[0]
    density = cv2.GaussianBlur(h, (5, 5), 0.9)
    mask = (density > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    return mask
