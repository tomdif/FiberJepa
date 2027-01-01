"""End at the goal *without* spoiling contact. Predict egress using latent dynamics.

This actor targets the complete image even when the evaluator only scores
the block. It has no access to success flags or simulator geometry.
"""

import torch

from .omni_v12_shoot import Shooting, error, limit


class ExitPolicy(Shooting):
    def reset(self, goal):
        super().reset(goal)
        self.leaving = False
        self.last_plan = None
        self.exit_rng = torch.Generator().manual_seed(31989)

    def route(self, z, v, g):
        # Reaching the other side of a block needs persistent *tangential*
        # motion. Sample clockwise and counterclockwise detours. Use the
        # calibrated free-motion law to steer back toward the goal. Keep any
        # candidate that gets close early. A separate variant just aims at
        # the final effector location.
        simple = self.method == "straight"
        n = 1 if simple else self.width
        idx = torch.arange(n)
        speed = torch.rand(n, 1, generator=self.exit_rng) * 0.37 + 0.24
        speed[:2] = 0.58
        side = (2 * (idx % 2) - 1)[:, None]
        switch = (idx // 2) % 5
        radius = 13 + torch.rand(n, 1, generator=self.exit_rng) * 9
        offset = 0.35 + torch.rand(n, 1, generator=self.exit_rng) * 0.8
        c = self.impulse.coeff
        point = z.expand(n, -1)
        last = v.expand(n, -1)
        best = torch.full((n,), float("inf"))
        first = None
        accumulated = torch.zeros(n)
        target = g[:, :2]
        for j in range(1 if simple else 6):
            direct = (target - point[:, :2] - c[0] * last) / c[1:].sum()
            if simple:
                return limit(direct, 0.58)[:, None].expand(-1, 3, -1).clone()
            ref = point[:, :2] - point[:, 2:4]
            phase = torch.atan2(ref[:, 1:], ref[:, :1]) + side * offset
            toward = (radius * torch.cat([phase.cos(), phase.sin()], 1) - ref - c[0] * last) / c[1:].sum()
            turn = (j < switch)[:, None]
            freestyle = torch.randn(n, 2, generator=self.exit_rng) * 0.38
            swing = torch.where((idx >= n * 3 // 4)[:, None], freestyle, toward)
            act = torch.where(turn, swing, direct)
            a = act * (speed / act.norm(dim=1, keepdim=True).clamp_min(0.0001)).clamp_max(1)
            if first is None:
                first = a
            point = self.impulse(point, last, a[:, None].expand(-1, 3, -1))
            obj = error(point, g)
            tip = (point[:, :2] - target).norm(dim=1)
            edge = ((point[:, :2] - 55.5).abs() - 51).clamp_min(0).sum(1)
            accumulated += 0.065 * obj + 0.7 * edge + 0.48
            loss = tip + 1.35 * obj + 3.0 * (obj - 2.4).clamp_min(0) + accumulated
            best = torch.minimum(best, loss)
            last = a
        return first[best.argmin()].view(1, 1, 2).expand(1, 3, -1).clone()

    @torch.inference_mode()
    def decide(self, image):
        z = self.actor.encode(image)
        if self.actor.last is not None and z[0, 7] < 250:
            z[:, :2] = self.actor.last[:, :2]
        g = self.actor.goal
        prev = self.actor.prev
        self.actor.last = z
        d = float(error(z, g))
        sep = float((z[:, :2] - z[:, 2:4]).norm())
        gap = float((z[:, :2] - g[:, :2]).norm())
        low = 1.6 if self.method == "tight" else 2.55
        high = low + 0.8
        self.leaving = d < (high if self.leaving else low)
        self.trace.append([d, sep, gap, int(self.leaving), float(g[0, 7])])
        if self.leaving:
            self.memory = None
            u = self.route(z, prev[:, -1], g)
        elif self.method == "only" or (self.method != "both" and sep > 27):
            self.memory = None
            return self.actor.decide(image)
        else:
            u, _ = self.search(z, prev, g)
        assert torch.isfinite(u).all()
        self.actor.prev = u
        return u[0].numpy()
