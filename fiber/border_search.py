"""Learn where a clipped pusher went and spend spare controls on distinct hypotheses.

All shapes are in camera pixels. Responses outside the camera are estimated
from the last visible position and the recorded commands on *training* episodes.
"""

from pathlib import Path

import numpy as np

from .occlusion import features


def fit(dst="models/edge_prior.npz", root="data"):
    from .anchor import fit_kernel
    from .data import Archive

    z = np.load(Path(root) / "pusht.full.npy")
    with Archive("pusht", root, prefix=len(z)) as db:
        ep = db.episodes
        act = db.act
        k = fit_kernel(z[:, :2], act, ep.windows(1, history=2))
        train = ep.train_mask[ep.ep]
        seen = np.isfinite(z[:, :2]).all(1) & (z[:, :2].min(1) > 10) & (z[:, :2].max(1) < 213)
        valid = ~np.isfinite(z[:, 0]) & np.isfinite(z[:, 2:]).all(1)
        times = np.maximum.accumulate(np.where(seen, np.arange(len(z)), -1))
        r = np.flatnonzero(train & valid)
        t = times[r]
        ok = (t >= 0) & (ep.ep[t] == ep.ep[r]) & (ep.st[t] >= 2)
        r, t = r[ok], t[ok]
        motion = act @ k[0] + np.roll(act, 1, 0) @ k[1] + np.roll(act, 2, 0) @ k[2]
        csum = np.vstack([np.zeros((1, 2)), np.cumsum(motion, dtype=np.float64, axis=0)])
        q = z[t, :2] + (csum[r] - csum[t])
        outside = np.abs(q - 111.5).max(1) - 111.5
        print("response", k.round(3), "samples", len(r), "episodes", len(np.unique(ep.ep[r])))
        print(
            "depth quantiles", np.percentile(outside, [0, 1, 5, 25, 50, 75, 95, 99, 100]).round(1)
        )
        print(
            "motion distance from T",
            np.percentile(np.linalg.norm(q - z[r, 2:4], axis=1), [1, 5, 25, 50, 75, 95, 99]).round(
                1
            ),
        )
        which = (outside > 2) & (outside < 110)
        freq = np.bincount(ep.ep[r])
        x = features(z[r])
        s = z[np.maximum(ep.offsets[ep.ep[r]], r - 25)]
        np.savez(
            dst, x=x[which], q=q[which], w=(freq[ep.ep[r]][which] ** -0.5), start=s[which], kernel=k
        )


def rim(image):
    """Find a thin circular cap discarded by the standard denoising step."""
    b = image[:, :, 2].astype(np.int16) - image[:, :, 0]
    y, x = np.where((b > 51) & (image[:, :, 0] < 157))
    if not len(x):
        return None
    pts = np.stack([x, y], 1).astype(float)
    a = (pts.max(0) + pts.min(0)) * 0.5
    close = (a < 5) | (a > 218.0)
    if not close.any() or np.ptp(pts, axis=0).max() > 18:
        return None
    for d in np.flatnonzero(close):
        a[d] = pts[:, d].max() - 6 if a[d] < 5 else pts[:, d].min() + 6
    return a.astype(np.float32)


def diagnostic_rows(db, offset, n=None):
    # A deliberately filtered development diagnostic, never used as a public panel.
    z = np.load("data/pusht.full.npy", mmap_mode="r")
    e = db.episodes
    valid = (
        np.isin(e.ep, e.study)
        & (e.st >= offset)
        & ~np.isfinite(z[:, 0])
        & np.isfinite(z[:, 2:]).all(1)
    )
    rows = []
    for j in np.unique(e.ep[valid]):
        r = e.offsets[j] + np.flatnonzero(valid[e.offsets[j] : e.offsets[j] + e.lengths[j]])
        idx = np.linspace(0, len(r) - 1, min(len(r), 4)).round().astype(int)
        rows.extend(r[idx] - offset)
    return np.asarray(rows)[:n]


class EdgeSearch:
    def __init__(self, file="models/edge_prior.npz"):
        with np.load(file) as data:
            self.x = data["x"]
            self.q = data["q"]
            self.w = data["w"]
            self.s = data["start"]

    def propose(self, g, z, anchor):
        # Retrieve distributions from related *training* situations.
        # Marginalize the starting location where a prior image was cropped.
        diff = (self.x - features(g)) / [14.0, 14.0, 12.0, 12.0]
        d = np.square(diff).sum(1)
        pos = np.nan_to_num(z[:2] - self.s[:, :2])
        d += np.minimum(np.square(pos / 80).sum(1), 4)
        top = np.argsort(d)[:280]
        w = self.w[top] * np.exp(-0.5 * (d[top] - d[top[0]]))
        w /= w.sum()
        q = self.q[top]
        # Spread across plausible adjacent locations, including the older
        # Gaussian mixture estimate and a fallback at the closest boundary.
        q = np.concatenate([q, np.atleast_2d(anchor)])
        w = np.r_[w * 0.80, 0.20]
        rng = np.random.default_rng(3689)
        a = q[rng.choice(len(q), size=1800, p=w)]
        d = a - 111.5
        i = np.argmax(abs(d), axis=1)
        j = np.arange(len(a))
        r = np.sign(d[j, i])
        a[j, 1 - i] += rng.normal(size=len(a)) * 13
        a[j, i] = 111.5 + r * np.maximum(117.5, abs(d[j, i]) + rng.normal(size=len(a)) * 5.5)
        return a

    def cover(self, predicted, plan, g, hist, cloud, kernel, visited=None):
        # Once the block matches, route remaining actions through unseen
        # high-probability destinations. Maintain approximate past coverage
        # across replans. The estimate uses the predicted path, never pixels
        # outside of the current camera or additional simulator calls.
        q = predicted[:, :2].copy()
        diff = predicted[:, 4:] - g[4:]
        edge = predicted[:, 2:4] - g[2:4] + 18.0 * np.stack([diff[:, 1], -diff[:, 0]], 1)
        good = (np.linalg.norm(edge, axis=1) < 6.5) & (np.linalg.norm(diff, axis=1) < 0.28)
        near = np.linalg.norm(q - g[:2], axis=1) < 17.0
        starts = np.flatnonzero(good & near)
        if not len(starts):
            return q
        start = int(starts[0])
        x = q[start]
        a = np.vstack([hist[-2:], plan])
        ki = np.linalg.inv(kernel[0])
        points = cloud.copy()
        if visited is not None and len(visited):
            gap = ((points[:, None] - visited[None]) ** 2).sum(2).min(1)
            points = points[gap > 6.6**2]
        for i in range(start, len(plan)):
            d = ((points - x) ** 2).sum(1)
            remaining = d > 6.6**2
            points, d = points[remaining], d[remaining]
            if not len(points):
                break
            # Choose the next center according to predicted coverage per action.
            cand = points[:: max(1, len(points) // 80)]
            sq = ((cand[:, None] - points[None]) ** 2).sum(2)
            score = np.exp(-sq / 65).sum(1) / (9 + np.linalg.norm(cand - x, axis=1))
            pick = score.argmax()
            local = sq[pick] < 56
            target = points[local].mean(0)
            delta = target - x - a[i + 1] @ kernel[1] - a[i] @ kernel[2]
            u = (delta @ ki).clip(-1, 1)
            y = x + u @ kernel[0] + a[i + 1] @ kernel[1] + a[i] @ kernel[2]
            # Avoid passing through the block on a long chord to another edge.
            if abs(y - 111.5).max() < 109:
                break
            plan[i] = u
            a[i + 2] = u
            x = q[i + 1] = y
        return q
