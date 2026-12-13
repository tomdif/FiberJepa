"""Bridge a measured within-chunk control response into future JEPA states.

The open-loop objective, last-block correction and comparison with the
frozen model follow PAARBench AdaJEPA v2 (MIT, see licenses/PAARBench.txt).
All mutable tensors have an independent row for each active episode.
"""

from __future__ import annotations

from collections import deque

import torch


def response(u, pv):
    """Batched ridge regression on measured substeps. Fit x and y jointly."""
    p, v = pv.split(2, -1)
    b = len(u)
    regressors = torch.stack((u, v[:, :, :-1]), -1).reshape(b, -1, 2).double()
    next_pair = torch.stack((p.diff(dim=2), v[:, :, 1:]), -1).reshape(b, -1, 2).double()
    scale = regressors.square().sum(1, keepdim=True).sqrt().clamp_min(1.0e-8)
    x = regressors / scale
    r = x.transpose(1, 2)
    eye = torch.eye(2, device=u.device, dtype=x.dtype)
    fit = torch.linalg.solve(r @ x + 0.001 * eye, r @ next_pair) / scale.transpose(1, 2)
    return fit.to(u.dtype)


def lift(coef, pv, u):
    """Compute the position and velocity response to every prefix of chunks.

    Each tap represents the same command at a different time. An endpoint
    responds to the projection along its tap vector. Paths with the same
    position can leave different velocities, which affect future chunks.
    """
    a, c = coef[:, 0].unbind(-1)
    b, d = coef[:, 1].unbind(-1)
    d = d.clamp(-1.0, 1.0)
    n, chunks, width, _ = u.shape
    length = chunks * width
    h = torch.arange(length, device=u.device)
    dt = (torch.arange(1, chunks + 1, device=u.device)[:, None] * width - 1) - h
    power = d[:, None].pow(h)
    summed = torch.cat([torch.zeros_like(power[:, :1]), power.cumsum(-1)], 1)
    wt = dt.clamp_min(0)
    valid = (dt >= 0).to(u.dtype)
    tp = (a[:, None, None] + (b * c)[:, None, None] * summed[:, wt]) * valid
    tv = c[:, None, None] * power[:, wt] * valid
    p0, v0 = pv[:, :1].split(2, -1)
    coast = summed[:, width::width]
    vel = power[:, width - 1 :: width] * d[:, None]
    commands = u.reshape(n, length, 2)
    p = p0 + (b[:, None] * coast)[..., None] * v0 + tp @ commands
    v = vel[..., None] * v0 + tv @ commands
    return torch.cat((p, v), -1)


class Rows:
    """AdamW with independent resets, clipping and bias correction for each row."""

    def __init__(self, seed, batch, lr):
        self.lr = lr
        self.count = torch.zeros(batch, device=seed.device)
        self.seed = seed[None]
        self.w = self.seed.expand(batch, -1).clone()
        self.m = torch.zeros_like(self.w)
        self.v = torch.zeros_like(self.w)

    @torch.no_grad()
    def reset(self, select):
        self.count.masked_fill_(select, 0)
        self.m.masked_fill_(select[:, None], 0)
        self.v.masked_fill_(select[:, None], 0)
        self.w.copy_(torch.where(select[:, None], self.seed, self.w))

    @torch.no_grad()
    def step(self, gradient):
        ok = gradient.isfinite().all(-1)
        g = torch.where(ok[:, None], gradient, 0.0)
        g = g / (g.norm(dim=-1, keepdim=True) + 1e-6).clamp_min(1.0)
        self.count.add_(1.0)
        self.m.lerp_(g, 0.1)
        self.v.mul_(0.999).addcmul_(g, g, value=0.001)
        m = self.m / (1.0 - 0.9 ** self.count[:, None])
        v = self.v / (1.0 - 0.999 ** self.count[:, None])
        self.w.mul_(1.0 - 0.01 * self.lr).addcdiv_(m, v.sqrt() + 1e-8, value=-self.lr)
        self.reset(~ok)


class FiberBridge:
    """One frozen encoder. One local pusher response and predictor delta per episode."""

    def __init__(
        self, wm, preprocessor, pred_lr=0.002, mix=0.8, horizon=5, steps=5, memory=6, **kwargs
    ):
        from models.hyper_lora import install_predictor_hyper_targets
        from paarbench.adapter import BaseWeightGuard

        self.wm, self.pre = wm, preprocessor
        self.lr = float(pred_lr)
        self.mix = float(mix)
        self.horizon = int(horizon)
        self.steps = int(steps)
        self.memory = int(memory)
        if (
            wm.concat_dim != 1
            or not 0.0 <= self.mix <= 1.0
            or min(self.lr, self.horizon, self.steps, self.memory) <= 0
        ):
            raise ValueError("Expected a channel-concatenated JEPA and positive training settings")
        self.device = next(wm.parameters()).device
        self.adim = int(wm.action_dim)
        self.pdim = int(wm.proprio_dim)
        self.history = int(wm.num_hist)
        wm.requires_grad_(False)
        self.lora_targets, self.norm_targets = install_predictor_hyper_targets(
            wm.predictor, scope="predlast_all", rank=2, scale=1.0
        )
        generator = torch.Generator().manual_seed(0)
        tensors = []
        for item in self.lora_targets:
            s = item.spec
            x = torch.randn(s.rank, s.in_features, generator=generator) / s.in_features**0.5
            tensors.extend((x, torch.zeros(s.out_features, s.rank)))
        for item in self.norm_targets:
            tensors.extend((torch.zeros(item.spec.features), torch.zeros(item.spec.features)))
        self.shapes = [x.shape for x in tensors]
        self.sizes = [x.numel() for x in tensors]
        self.seed = torch.cat([x.flatten() for x in tensors]).to(self.device)
        self.guard = BaseWeightGuard(wm)
        self.original = wm.rollout
        self._clear()
        wm.rollout = self.rollout

    def _disable(self):
        for t in self.lora_targets:
            t.module.clear_lora()
        for t in self.norm_targets:
            t.module.clear_affine()

    def _clear(self):
        self._disable()
        self.window = deque(maxlen=self.memory)
        self.raw = []
        self.rows = None
        self.coef = None
        self.refresh = False
        self.brakes = None
        self.loss = None

    def _apply(self, w, width=1):
        data = iter(
            x.reshape(len(w), *s).repeat((width,) + (1,) * len(s))
            for x, s in zip(w.split(self.sizes, 1), self.shapes)
        )
        for t in self.lora_targets:
            t.module.set_lora(next(data), next(data))
        for t in self.norm_targets:
            t.module.set_affine(next(data), next(data))

    def on_episode_start(self, obs_0, goal):
        self.guard.restore()
        self._clear()
        return {}

    def _tensor(self, t):
        return torch.as_tensor(t, device=self.device, dtype=torch.float32)

    def _physical(self, a):
        return a.reshape(len(a), a.shape[1], -1, 2) * self.ascale + self.amean

    @torch.no_grad()
    def on_transition(self, obs_0, actions, rollout_obs, frameskip):
        h = int(frameskip)
        batch, length, dim = actions.shape
        end = rollout_obs["visual"].shape[1] - 1
        start = end - length * h
        if start < 0 or dim != h * 2 or h < 2:
            raise ValueError("Expected planar action chunks and their bounding observations")
        if self.rows is None:
            self.rows = Rows(self.seed, batch, self.lr)
            self.amean, self.ascale = map(self._tensor, (self.pre.action_mean, self.pre.action_std))
            self.pmean, self.pscale = map(
                self._tensor, (self.pre.proprio_mean, self.pre.proprio_std)
            )
            self.brakes = torch.zeros_like(self.rows.count)
        if batch != len(self.rows.w):
            raise ValueError("Batch changed mid-episode")
        pv = self._tensor(rollout_obs["proprio"])
        if pv.shape[-1] != 4 or pv.shape[1] != end + 1:
            raise ValueError("Expected synchronous position and velocity feedback")

        def obs(i):
            raw = {k: v[:, i : i + 1] for k, v in rollout_obs.items()}
            return {k: self._tensor(v) for k, v in self.pre.transform_obs(raw).items()}

        for j in range(length):
            t = start + h * j
            act = self._tensor(actions[:, j : j + 1]).detach().clone()
            command = self._physical(act)
            sensor = pv[:, None, t : t + h + 1].clone()
            self.raw.append((command, sensor))
            z = self.wm.encode(obs(t), act)
            target = self.wm.encode_obs(obs(t + h))
            self.window.append((z, target, command, sensor[:, 0, :1]))
        self.refresh = True
        return {}

    def _coded(self, pv, u, coef):
        q = (lift(coef, pv, u) - self.pmean) / self.pscale
        return self.wm.encode_proprio(q.clamp(-5.0, 5.0)).repeat(1, 1, self.wm.num_proprio_repeat)

    def _splice(self, y, c, a):
        split = self.adim + self.pdim
        predicted = y[..., -split : -self.adim]
        state = torch.lerp(predicted, c[:, :, None].expand_as(predicted), self.mix)
        return torch.cat([y[..., :-split], state, a[..., -self.adim :]], -1)

    def _error(self, y, target):
        obs, _ = self.wm.separate_emb(y)
        return sum((obs[k] - target[k]).square().flatten(1).mean(1) for k in ("visual", "proprio"))

    @torch.no_grad()
    def _brake(self):
        # This compares raw predictive errors before the latest sample is used.
        z, truth, _, _ = self.window[-1]
        current = self._error(self.wm.predict(z)[:, -1:], truth)
        self._disable()
        base = self._error(self.wm.predict(z)[:, -1:], truth)
        brake = (current > 1.25 * base) | ~current.isfinite()
        self.rows.reset(brake)
        self.brakes.add_(brake.float())

    @torch.no_grad()
    def _windows(self):
        # Slice at each depth to keep only windows with a measured target.
        windows = []
        data = list(self.window)
        n = len(data)
        z0 = torch.cat([t[0] for t in data])
        for depth in range(min(self.horizon, n)):
            active = data[depth:]
            target = {k: torch.cat([t[1][k] for t in active]) for k in ("visual", "proprio")}
            code = ref = None
            if depth + 1 < min(self.horizon, n):
                count = len(active) - 1
                u = torch.cat(
                    [torch.cat([v[2] for v in data[i : i + depth + 1]], 1) for i in range(count)]
                )
                pv = torch.cat([t[3] for t in data[:count]])
                code = self._coded(pv, u, self.coef.repeat(count, 1, 1))[:, -1:]
                ref = torch.cat([t[0] for t in active[1:]])
            windows.append((len(active), target, code, ref))
        return z0, windows

    def _objective(self, w, z, windows):
        total = 0.0
        for size, truth, code, ref in windows:
            self._apply(w, size)
            y = self.wm.predict(z[:, -self.history :])[:, -1:]
            total = total + self._error(y, truth).reshape(size, len(w)).mean(0)
            if ref is not None:
                state = self._splice(y[: len(ref)], code, ref)
                z = torch.cat((z[: len(ref)], state), dim=1)
        return total / len(windows)

    @torch.enable_grad()
    def before_plan(self, obs):
        if not self.refresh:
            return {}
        if self.coef is not None:
            self._brake()
        controls, proprio = (torch.cat(t, 1) for t in zip(*self.raw))
        self.coef = response(controls, proprio)
        z, windows = self._windows()
        for _ in range(self.steps):
            weights = self.rows.w.detach().requires_grad_(True)
            loss = self._objective(weights, z, windows)
            grad = torch.autograd.grad(loss.sum(), weights)[0]
            self.rows.step(grad)
        self.loss = loss.detach()
        self._apply(self.rows.w)
        self.refresh = False
        return {"bridge/loss": float(self.loss.mean()), "bridge/depth": float(len(windows))}

    def rollout(self, obs_0, act):
        if self.coef is None or self.mix == 0.0:
            return self.original(obs_0=obs_0, act=act)
        if obs_0["visual"].shape[1] != 1 or len(act) != len(self.coef):
            raise ValueError("Expected a single current frame per matched episode")
        # Same predictor, history and action encoding as the base rollout.
        # Update the proprioceptive tokens that condition the next forecast.
        pv = obs_0["proprio"] * self.pscale + self.pmean
        code = self._coded(pv, self._physical(act), self.coef)
        z = self.wm.encode(obs_0, act[:, :1])
        for i in range(act.shape[1]):
            y = self.wm.predict(z[:, -self.history :])[:, -1:]
            if i + 1 < act.shape[1]:
                action = self.wm.encode_act(act[:, i + 1 : i + 2])
                a = action[:, :, None].expand(-1, -1, y.shape[2], -1)
                a = a.repeat(1, 1, 1, self.wm.num_action_repeat)
            else:
                a = y
            z = torch.cat((z, self._splice(y, code[:, i : i + 1], a)), 1)
        return self.wm.separate_emb(z)[0], z

    def metrics(self):
        return {
            "bridge/observed": float(len(self.raw)),
            "bridge/brakes": 0.0 if self.brakes is None else float(self.brakes.mean()),
        }
