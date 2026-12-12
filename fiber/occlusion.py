"""A compact conditional distribution over missing pusher centers.

Fit only on training episodes. Targets for out-of-frame centers come from
integrating the response of the earlier *visible* pusher to logged actions.
No pusher state labels and no frame search during inference.
"""

from pathlib import Path

import numpy as np

from .anchor import fit_kernel
from .data import Archive
from .vision import observe


def features(z):
    return np.concatenate([z[..., 2:4] - 112, z[..., 4:6] * 25], -1)


def fit(root="data", out="models/border.npz", components=28):
    from sklearn.mixture import GaussianMixture

    z = np.load(Path(root) / "pusht.optical.npy")
    with Archive("pusht", root, prefix=len(z)) as db:
        ep = db.episodes
        a = db.act
        k = fit_kernel(z[:, :2], a, ep.windows(1, history=2))
        rows = np.where(~np.isfinite(z[:, 0]) & ep.train_mask[ep.ep[: len(z)]])[0]
        # Re-extract any partial observations from legacy caches.
        gaps = rows[~np.isfinite(z[rows, 2:]).all(1)]
        for chunk in np.array_split(gaps, max(1, len(gaps) // 64)):
            if len(chunk):
                z[chunk] = observe("pusht", db.frames(chunk))
        ok = np.isfinite(z).all(1) & (z[:, :2].min(1) > 11) & (z[:, :2].max(1) < 212)
        estim = []
        for r in rows:
            t = r - 1
            while t > r - ep.st[r] + 2 and not ok[t]:
                t -= 1
            if not ok[t] or ep.st[t] < 2 or not np.isfinite(z[r, 2:]).all():
                continue
            u = a[np.arange(t, r)[:, None] - np.arange(3)]
            d = np.einsum("blk,lkd->d", u, k)
            estim.append(np.r_[features(z[r]), z[t, :2] + d])
    gm = GaussianMixture(components, random_state=516, reg_covar=14, n_init=5, max_iter=250)
    gm.fit(np.array(estim, dtype=np.float64))
    np.savez(out, weight=gm.weights_, mean=gm.means_, cov=gm.covariances_)
    print("Fitted missing-center prior with", len(estim), "training crops", out)


class Border:
    def __init__(self, path="models/border.npz"):
        with np.load(path) as f:
            cov = f["cov"]
            self.mx = f["mean"][:, :4]
            self.my = f["mean"][:, 4:]
            self.P = np.linalg.inv(cov[:, :4, :4])
            self.logw = np.log(f["weight"]) - 0.5 * np.linalg.slogdet(cov[:, :4, :4])[1]
            self.gain = self.P @ cov[:, :4, 4:]

    def estimate(self, z):
        d = features(z)[..., None, :] - self.mx
        l = self.logw - 0.5 * np.einsum("...mi,mij,...mj->...m", d, self.P, d)
        pred = self.my + np.einsum("...mi,mij->...mj", d, self.gain)
        w = np.exp(l - l.max(-1, keepdims=True))
        # Pick the mode that also covers nearby components.
        dist2 = np.square(pred[..., None, :, :] - pred[..., :, None, :]).sum(-1)
        sm = w[..., None, :] * np.exp(-dist2 / 160.0)
        v = sm.sum(-1).argmax(-1)
        ww = sm[np.arange(len(v)), v]
        return ((ww[..., None] * pred).sum(-2) / ww.sum(-1, keepdims=True)).astype(np.float32)


if __name__ == "__main__":
    fit()
