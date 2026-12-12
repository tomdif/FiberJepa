"""Episode-local correction for PAARBench's channel-concatenated pushing models."""

from __future__ import annotations

import torch


def impulse(command, proprio):
    """Fit displacement and next velocity to command and current velocity.

    Shapes B x N x H x 2 and B x N x (H+1) x 4. Fit jointly over the two
    axes, independently per episode. Velocity units are arbitrary. An
    impulse affects position immediately, then via velocity on later ticks.
    """
    p, v = proprio.split(2, dim=-1)
    x = torch.stack((command, v[:, :, :-1]), -1).reshape(command.shape[0], -1, 2).double()
    y = torch.stack((p.diff(dim=2), v[:, :, 1:]), -1).reshape_as(x).double()
    scale = x.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
    x = x / scale
    k = x.transpose(1, 2)
    eye = torch.eye(2, device=x.device, dtype=x.dtype)
    beta = torch.linalg.solve(k @ x + 1e-3 * eye, k @ y) / scale
    a, c = beta[:, 0].unbind(1)
    b, d = beta[:, 1].unbind(1)
    d = d.clamp(-1, 1)
    taps = [a]
    coast = torch.zeros_like(a)
    for _ in range(1, command.shape[2]):
        coast = 1 + coast * d
        taps.append(a + b * c * coast)
    h = torch.stack(taps[::-1], -1)
    h = torch.where(h.norm(dim=-1, keepdim=True) > 1e-6, h, torch.ones_like(h))
    return (h / h.norm(dim=-1, keepdim=True)).to(command.dtype)


def split_paths(controls, taps):
    """The residual path is orthogonal to the fitted endpoint row."""
    row = taps[:, None, :, None]
    endpoint = (controls * row).sum(2)
    motion = endpoint[:, :, None] * row
    return endpoint, controls - motion


def features(controls, taps):
    """Bound the influence of extreme queries, retaining the gradient near zero."""
    end, path = split_paths(controls, taps)
    # Actions are centered at physical rest, expressed in training standard deviations.
    # Give translations and equal-endpoint changes separate, dimension-adjusted scales.
    e = end / (2 + end.square().sum(-1, keepdim=True)).sqrt()
    r = path.flatten(2)
    r = r / (r.shape[2] - 2 + r.square().sum(-1, keepdim=True)).sqrt()
    return torch.cat((torch.ones_like(e[:, :, :1]), e, r), dim=-1)


def fit(phi, errors, ridge):
    """Return B independent maps from a query to a flattened latent discrepancy."""
    x = phi.double()
    trans = x.transpose(1, 2)
    gram = x @ trans
    eye = torch.eye(gram.shape[1], device=x.device, dtype=x.dtype)
    w = trans @ torch.linalg.solve(gram + ridge * eye, errors.flatten(2).double())
    return w.to(errors.dtype)


class FiberResponse:
    """A single shared frozen predictor and one short regression per episode."""

    def __init__(self, wm, preprocessor, ridge=1.0, **kwargs):
        from paarbench.adapter import BaseWeightGuard

        self.ridge = float(ridge)
        if self.ridge <= 0 or int(wm.concat_dim) != 1:
            raise ValueError("Expected positive ridge and a channel-concatenated model")
        self.wm = wm
        self.pre = preprocessor
        self.device = next(wm.parameters()).device
        self.act_dim = int(wm.action_dim)
        self.guard = BaseWeightGuard(wm)
        self.base_rollout = wm.rollout
        self.base_predict = wm.predict
        self._clear()
        wm.rollout = self._rollout
        wm.predict = self._predict

    def _clear(self):
        self.samples = []
        self.taps = None
        self.map = None
        self.correction = None
        self.depth = 0
        self.offset = None
        self.spread = None
        self.shape = None

    def on_episode_start(self, obs_0, goal):
        self.guard.restore()
        self._clear()
        return {}

    def _encode(self, frames, t):
        batch = self.pre.transform_obs({k: v[:, t : t + 1] for k, v in frames.items()})
        return {k: v.to(self.device) for k, v in batch.items()}

    @torch.no_grad()
    def on_transition(self, obs_0, actions, rollout_obs, frameskip):
        # Some evaluators return the whole prefix. Only use the most recent chunk.
        n = int(actions.shape[1])
        h = int(frameskip)
        first = rollout_obs["visual"].shape[1] - 1 - n * h
        if first < 0 or actions.shape[-1] != h * 2 or h < 2:
            raise ValueError("Expected consecutive planar commands and their bounding observations")
        self.offset = torch.as_tensor(
            self.pre.action_mean, device=self.device, dtype=torch.float32
        ).reshape(1, 1, 1, 2)
        self.spread = torch.as_tensor(
            self.pre.action_std, device=self.device, dtype=torch.float32
        ).reshape(1, 1, 1, 2)
        physical = torch.as_tensor(rollout_obs["proprio"], device=self.device, dtype=torch.float32)
        for i in range(n):
            t = first + i * h
            action = actions[:, i : i + 1].detach().to(self.device)
            obs = self._encode(rollout_obs, t)
            nxt = self._encode(rollout_obs, t + h)
            # Each MPC call starts from one real image and no synthetic context.
            z = self.wm.encode(obs, action)
            predicted = self.base_predict(z)[:, -1:, :, : -self.act_dim]
            measured = self.wm.encode(nxt, action)[:, -1:, :, : -self.act_dim]
            error = measured - predicted
            self.shape = tuple(error.shape[2:])
            self.samples.append(
                (
                    action.reshape(-1, 1, h, 2).clone(),
                    physical[:, None, t : t + h + 1].clone(),
                    error,
                )
            )
        return {}

    @torch.no_grad()
    def before_plan(self, obs):
        if not self.samples:
            return {}
        u, p, r = (torch.cat(parts, dim=1) for parts in zip(*self.samples))
        self.taps = impulse(u * self.spread + self.offset, p)
        phi = features(u + self.offset / self.spread, self.taps)
        self.map = fit(phi, r, self.ridge)
        return {"fiber/fit_steps": float(u.shape[1])}

    def _rollout(self, obs_0, act):
        if self.map is None:
            return self.base_rollout(obs_0=obs_0, act=act)
        b, n, d = act.shape
        if b != self.map.shape[0] or d != self.taps.shape[-1] * 2 or obs_0["visual"].shape[1] != 1:
            raise ValueError("The adaptation needs aligned single-frame pushing batches")
        query = act.reshape(b, n, d // 2, 2) + self.offset / self.spread
        shift = (features(query, self.taps) @ self.map).reshape(b, n, *self.shape)
        depth = torch.arange(1, n + 1, device=shift.device, dtype=shift.dtype)
        self.correction = shift / depth[None, :, None, None]
        self.depth = 0
        try:
            result = self.base_rollout(obs_0=obs_0, act=act)
            if self.depth != n:
                raise ValueError("Mismatch between predictor calls and model steps")
            return result
        finally:
            self.correction = None
            self.depth = 0

    def _predict(self, z):
        y = self.base_predict(z)
        if self.correction is None:
            return y
        i = self.depth
        self.depth += 1
        pred = y[:, -1:, :, : -self.act_dim] + self.correction[:, i : i + 1]
        # Keep all history tokens and the model's action channels intact.
        row = torch.cat((pred, y[:, -1:, :, -self.act_dim :]), dim=-1)
        return torch.cat((y[:, :-1], row), dim=1)

    def metrics(self):
        return {"fiber/observed_chunks": float(len(self.samples))}
