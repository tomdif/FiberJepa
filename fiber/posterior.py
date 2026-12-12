"""Coverage of ambiguous endpoints with the same two observations and action budget."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .border_search import rim
from .evaluate import sha
from .examine import VerifiedPush
from .missing import load_hidden
from .vision import observe


@dataclass
class Track:
    agent: np.ndarray
    step: int
    pdf: np.ndarray | None = None
    visited: np.ndarray | None = None


class Coverage:
    """Quadrature over pusher targets. Exclude positions covered by previous actions."""

    def __init__(self, res=3, radius=7.5):
        self.spacing = res
        self.radius = radius
        self.ticks = np.arange(-120, 345, res, dtype=np.float32)
        self.q = np.stack(np.meshgrid(self.ticks, self.ticks), -1)
        self.grid = self.q.reshape(-1, 2)
        d = self.grid - 111.5
        self.outside = np.abs(d).max(1) >= 117.5
        self.mask = self.outside & (np.abs(d).max(1) <= 190.0)
        self.support = self.grid[self.mask]
        k = np.arange(-4, 5) * res
        r2 = k[None] ** 2 + k[:, None] ** 2
        self.disk = 1.0 / (1.0 + np.exp((np.sqrt(r2) - radius) / 0.7))
        self.disk = self.disk.astype(np.float32)

    def heat(self, pdf):
        return cv2.filter2D(
            pdf.reshape(self.q.shape[:2]), -1, self.disk, borderType=cv2.BORDER_CONSTANT
        ).reshape(-1)

    def to_pdf(self, samples, weight=None):
        n = len(self.ticks)
        idx = np.rint((samples - self.ticks[0]) / self.spacing).astype(np.int64).clip(0, n - 1)
        v = np.bincount(idx[:, 0] + idx[:, 1] * n, weights=weight, minlength=n * n)
        return v.astype(np.float32) / max(float(v.sum()), 1e-12)

    def cull(self, pdf, p):
        near = np.rint((p - self.ticks[0]) / self.spacing).astype(int)
        c = (np.arange(-4, 5)[:, None] + near[1]).clip(0, len(self.ticks) - 1)
        r = (np.arange(-4, 5) + near[0]).clip(0, len(self.ticks) - 1)
        ids = (c * len(self.ticks) + r).ravel()
        ids = ids[np.square(self.grid[ids] - p).sum(1) < self.radius**2]
        pdf[ids] = 0

    def choice(self, pdf, point=None, outer=False, efficiency=1.0):
        mass = self.heat(pdf)
        if outer:
            mass *= self.outside
        top = np.flatnonzero(mass > mass.max() * 0.006)
        if not len(top):
            return None
        loc = self.grid[top]
        score = mass[top]
        if point is not None:
            travel = np.abs(loc - point).max(1)
            score = score / (8 + travel) ** efficiency
        return loc[score.argmax()].copy()

    @staticmethod
    def detour(start, target, g):
        # Plan outside the projected silhouette after the intended T motion.
        # Only the estimated pose is used. Off-screen corners are valid.
        c = g[2:4]
        d = target - start
        if np.square(d).sum() < 1:
            return target
        t = np.clip(((c - start) @ d) / (d @ d), 0.0, 1.0)
        if np.linalg.norm(start + t * d - c) >= 46 or t < 0.01:
            return target
        if abs(start - 111.5).max() < 109:
            return None
        # Compare the four exterior corners. Preserve the current edge until
        # the chord to the target is clear.
        side = int(np.argmax(abs(start - 111.5)))
        corner = np.full((2, 2), 111.5, np.float32)
        corner[:, side] += 126 * np.sign(start[side] - 111.5)
        corner[:, 1 - side] += [-126.0, 126.0]
        distance = np.linalg.norm(corner - target, axis=1) + np.linalg.norm(corner - start, axis=1)
        return corner[distance.argmin()]

    def route(self, track, plan, g, hist, density, kernel, outer, visited, efficiency):
        # Find a place to start sweeping while the model predicts the T will
        # remain in tolerance. Retain earlier pushes needed to reach the goal.
        q = track[:, :2].copy()
        turn = track[:, 4:] - g[4:]
        edge = track[:, 2:4] - g[2:4] + 18 * np.stack([turn[:, 1], -turn[:, 0]], 1)
        good = (np.linalg.norm(edge, axis=1) < 5.8) & (np.linalg.norm(turn, axis=1) < 0.24)
        pdf = density.copy()
        for x in visited:
            self.cull(pdf, x)
        dest = self.choice(pdf, outer=outer)
        if dest is None:
            return plan, q[-1], visited
        ready = None
        for i in np.flatnonzero(good):
            if i + 1 >= len(q):
                break
            fresh = np.linalg.norm(q[i] - track[i, 2:4]) > 43
            if (fresh or np.linalg.norm(q[i] - dest) < 11) and self.detour(
                q[i], dest, g
            ) is not None:
                ready = int(i)
                break
        if ready is None:
            return plan, q[-1], visited
        a = np.vstack([hist[-2:], plan])
        inverse = np.linalg.inv(kernel[0])
        seen = []
        for i in range(ready, len(plan)):
            x = q[i]
            self.cull(pdf, x)
            seen.append(x.copy())
            target = self.choice(pdf, x, outer, efficiency)
            if target is None:
                a[i + 2 :] = 0.0
                break
            step = self.detour(x, target, g)
            if step is None:
                step = dest
                if self.detour(x, step, g) is None:
                    a[i + 2 :] = 0.0
                    break
            coast = a[i + 1] @ kernel[1] + a[i] @ kernel[2]
            u = ((step - x - coast) @ inverse).clip(-1, 1)
            a[i + 2] = u
            q[i + 1] = x + u @ kernel[0] + coast
        used = a[2:]
        end = track[0, :2] + (a[2:] @ kernel[0] + a[1:-1] @ kernel[1] + a[:-2] @ kernel[2]).sum(0)
        seen.append(end)
        return used, end, np.vstack([visited, np.asarray(seen)])


class PosteriorPush(VerifiedPush):
    def __init__(
        self, path, contact, hidden, weight=0.8, temperature=1.0, efficiency=1.0, radius=7.5, **kw
    ):
        assert kw["schedule"] == [25] and kw["commit"] == 25
        super().__init__(path, contact, **kw)
        self.density = load_hidden(hidden, "cpu") if weight else None
        self.cloud = Coverage(radius=radius)
        self.weight = weight
        self.power = 1.0 / temperature
        self.efficiency = efficiency
        self.meta.update(
            model="PosteriorPush",
            hidden=sha(hidden) if weight else None,
            weight=weight,
            temperature=temperature,
            efficiency=efficiency,
            radius=radius,
        )
        if self.density is not None:
            self.meta["parameters"] += sum(p.numel() for p in self.density.parameters())

    def posterior(self, z, g, hist, start):
        grid = self.cloud
        pdf = np.zeros(len(grid.grid), np.float32)
        if self.density is not None:
            p = (
                self.density.distribution(z, g, hist, grid.support, start).astype(float)
                ** self.power
            )
            pdf[grid.mask] = p / max(p.sum(), 1e-100)
        if self.weight < 1.0:
            x, y = (g, z) if start else (z, g)
            mean = self.border.estimate(y[None])[0]
            old = self.edge.propose(y, x, mean)
            old = grid.to_pdf(old) * grid.outside
            pdf = pdf * self.weight + old * ((1.0 - self.weight) / max(1e-8, old.sum()))
        return pdf

    @torch.no_grad()
    def recurrent(self, obs, states):
        z, g = [observe("push_edge", frames) for frames in (obs.current, obs.goal)]
        step = 0 if states[0] is None else states[0].step
        for x, images in [(z, obs.current), (g, obs.goal)]:
            for j in np.flatnonzero(~np.isfinite(x[:, 0])):
                cap = rim(images[j])
                if cap is not None:
                    x[j, :2] = cap
            bad = ~np.isfinite(x[:, 2:]).all(1)
            x[bad, 2:] = np.array([112.0, 112.0, 1.0, 0.0])
        needs = {}
        for j in range(len(z)):
            hz = not np.isfinite(z[j, 0])
            hg = not np.isfinite(g[j, 0])
            h = obs.history[j]
            if hz and step:
                z[j, :2] = states[j].agent
            if not hg and (not hz or step):
                continue
            prev = np.zeros((0, 2), np.float32)
            src = None
            if hz and not step:
                src = self.posterior(z[j], g[j], h, True)
            if hg:
                if step and states[j].pdf is not None:
                    dest = states[j].pdf
                    prev = states[j].visited
                else:
                    dest = self.posterior(z[j], g[j], h, False)
                g[j, :2] = self.cloud.choice(dest, outer=True)
            if src is not None:
                q = self.cloud.choice(src, outer=True)
                z[j, :2] = q
                if not hg:
                    # A plan through g + q - x reaches the target if the
                    # actual (unobserved) starting position is x.
                    dest = self.cloud.to_pdf(g[j, :2] + q - self.cloud.grid, src)
            needs[j] = (dest, prev, hg)
        if step == 0:
            z[:, :2] += self.startup * obs.history[:, -1]

        def to(x):
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)

        zt, gt, hist = map(to, (z, g, obs.history))
        actions = self.search(zt, gt, hist, 25, step)
        out = actions.cpu().numpy().copy()
        end = (self.filters[25].path(hist, actions)[:, -1] + zt[:, :2]).cpu().numpy()
        new = [Track(x, step + 1) for x in end]
        if needs:
            idx = list(needs)
            pred, _ = self.verifier.rollout(zt[idx], hist[idx], actions[idx], True)
            for j, track in zip(idx, pred.cpu().numpy()):
                mass, prev, outer = needs[j]
                trail = np.vstack([z[j], track])
                out[j], point, seen = self.cloud.route(
                    trail,
                    out[j],
                    g[j],
                    obs.history[j],
                    mass,
                    self.kernel,
                    outer,
                    prev,
                    self.efficiency,
                )
                new[j] = Track(point, step + 1, mass, seen)
        return out, new
