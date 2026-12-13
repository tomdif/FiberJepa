"""Transfer each planner command chunk to the pretrained model's response.

Only the copy sent into the predictor changes. The original commands go
to the environment. All mutable quantities are independent across rows.
"""

from __future__ import annotations

from collections import deque

import torch

if __package__ == "experiments.paarbench.fiber_transport":
    from ..fiber_bridge.adapter import FiberBridge
else:
    from fiber_bridge_core import FiberBridge

# Rounded coefficients fitted to the 4,000 source trajectories, see
# experiments.paarbench.maze_response. Rows correspond to command and
# previous velocity. Columns correspond to displacement and next velocity.
SOURCE = [[0.03561133, 1.18516049], [0.04964389, 0.98814839]]
WIDTH = 5


def identify(u, states, source):
    """Reweighted regression. Reduce the effect of observations made at walls."""
    p, v = states.split(2, -1)
    x = torch.stack([u.clamp(-1, 1), v[:, :, :-1].clamp(-5, 5)], -1)
    y = torch.stack([p.diff(dim=2), v[:, :, 1:]], -1)
    x, y = (a.reshape(len(u), -1, 2).double() for a in (x, y))
    weight = torch.ones_like(x[..., :1])
    eye = torch.eye(2, dtype=x.dtype, device=x.device)
    for _ in range(4):
        z = (x * weight).transpose(1, 2)
        cov = z @ x
        coef = torch.linalg.solve(cov + 1.0e-7 * eye, z @ y)
        residual = (x @ coef - y).norm(dim=-1, keepdim=True)
        cutoff = (2.0 * residual.median(1, keepdim=True).values).clamp_min(1.0e-4)
        weight = (residual <= cutoff).double()
    support = weight.sum(1).squeeze(-1)
    det = cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1].square()
    valid = (det > 1.0e-5) & (support >= 5) & coef.isfinite().all((1, 2))
    valid &= (coef[:, 0, 1] > 0.10) & (coef[:, 0, 1] < 20)
    valid &= (coef[:, 1, 1] > 0) & (coef[:, 1, 1] <= 1.001)
    valid &= (coef[:, :, 0].abs() < 1.0).all(-1)
    # Suppress numerical scatter under nominal motion.
    changed = (coef[:, 0, 1] - source[0, 1]).abs() > 0.04
    changed |= (coef[:, 1, 1] - source[1, 1]).abs() > 0.018
    return torch.where((valid & changed)[:, None, None], coef.to(u.dtype), source)


def moments(coef, width=WIDTH):
    """Linear map from incoming speed and a chunk into translation and exit speed."""
    a, c = coef[..., 0, :].unbind(-1)
    b, d = coef[..., 1, :].unbind(-1)
    decay = d[..., None] ** torch.arange(width, device=d.device)
    running = torch.cat([torch.zeros_like(decay[..., :1]), decay.cumsum(-1)], -1)
    point = a[..., None] + (b * c)[..., None] * running[..., :-1].flip(-1)
    speed = c[..., None] * decay.flip(-1)
    drift = torch.stack([b * running[..., -1], d**width], -1)
    return torch.cat([drift[..., None], torch.stack((point, speed), -2)], -1)


def correction(coef, source):
    """Minimum command change to match both moments in unconstrained free space."""
    baseline = moments(source.double())
    residual = moments(coef.double()) - baseline
    return (torch.linalg.pinv(baseline[:, 1:]) @ residual).to(coef.dtype)


def translate(u, incoming, coef, matrix):
    """Lift each desired chunk with its own incoming speed.

    Propagate the unconstrained velocity to chunk boundaries, then limit
    the boundary estimates. Collisions and clipping break the linear identity.
    """
    batch, steps, width, _ = u.shape
    v0 = incoming.clamp(-5, 5)
    c, d = coef[:, 0, 1], coef[:, 1, 1]
    q = torch.arange(steps * width, device=u.device)
    lag = q[::width, None] - q - 1
    power = d[:, None].pow(q)
    kernel = c[:, None, None] * power[:, lag.clamp_min(0)] * (lag >= 0)
    speed = kernel @ u.clamp(-1, 1).reshape(batch, -1, 2)
    speed = speed + power[:, ::width, None] * v0
    vector = torch.cat([speed.clamp(-5, 5).unsqueeze(2), u.clamp(-1, 1)], 2)
    return matrix[:, None] @ vector


class FiberTransport(FiberBridge):
    """Match the measured change in dynamics before adapting the predictor."""

    def __init__(self, wm, preprocessor, strength=0.8, **kwargs):
        self.strength = float(strength)
        super().__init__(wm, preprocessor, **kwargs)
        if self.mix != 0.0 or not 0 <= self.strength <= 1:
            raise ValueError("Use action transport alone with a bounded strength")
        self.source = self._tensor(SOURCE)

    def _clear(self):
        super()._clear()
        self.fitted = None
        self.correction = None

    def transform(self, a, pv):
        if self.correction is None or self.strength == 0.0:
            return a
        u = self._physical(a)
        if u.shape[2] != WIDTH:
            raise ValueError("Expected five commands per chunk")
        delta = translate(u, pv[..., 2:4], self.fitted, self.correction)
        # Smoothly limit extrapolation beyond the source command range.
        update = 1.8 * torch.tanh(delta / 1.8) * self.strength
        return a + (update / self.ascale).flatten(2)

    @torch.no_grad()
    def before_plan(self, obs):
        if self.refresh:
            u, pv = (torch.cat(t, 1) for t in zip(*self.raw))
            self.fitted = identify(u, pv, self.source)
            self.correction = correction(self.fitted, self.source)
            # Re-encode every training window with the current estimate.
            # The observation part of the input and the targets are frozen.
            new = deque(maxlen=self.memory)
            for z, target, command, start in self.window:
                a = ((command - self.amean) / self.ascale).flatten(2)
                updated = self.wm.replace_actions_from_z(z.clone(), self.transform(a, start))
                new.append((updated, target, command, start))
            self.window = new
        return super().before_plan(obs)

    def rollout(self, obs_0, act):
        if self.correction is not None:
            pv = obs_0["proprio"] * self.pscale + self.pmean
            act = self.transform(act, pv)
        return self.original(obs_0=obs_0, act=act)
