"""Equivariant path-dependent JEPA for planar rigid interaction."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .anchor import Fiber, dct, fit_kernel
from .data import Archive, Episodes
from .vision import observe


def rot(x, r):
    """Complex product. r is a point on the unit circle."""
    return torch.stack(
        (
            x[..., 0] * r[..., 0] - x[..., 1] * r[..., 1],
            x[..., 1] * r[..., 0] + x[..., 0] * r[..., 1],
        ),
        -1,
    )


def local(x, r):
    return torch.stack(
        (
            x[..., 0] * r[..., 0] + x[..., 1] * r[..., 1],
            x[..., 1] * r[..., 0] - x[..., 0] * r[..., 1],
        ),
        -1,
    )


def frame_loss(z, y):
    # Transform both visual centroids to a point on their broad edge.
    # The displacement is approximately 1/3 of the observed silhouette length.
    r = z[..., 4:6] - y[..., 4:6]
    u = z[..., 2:4] - y[..., 2:4]
    edge = u + 18.0 * torch.stack([r[..., 1], -r[..., 0]], -1)
    return edge.square().sum(-1), r.square().sum(-1)


def mlp(din, h, dout, n=3):
    return nn.Sequential(
        nn.Linear(din, h),
        nn.SiLU(),
        *(m for _ in range(n - 1) for m in (nn.Linear(h, h), nn.SiLU())),
        nn.Linear(h, dout),
    )


class Push(nn.Module):
    """The forward module only sees a local co-rotating pusher and its desired move.

    A learned interaction code augments equivariant moment tokens. Both sides
    share the same encoder. The visible anchor prevents constant-code collapse.
    """

    def __init__(self, kernel, h=25, hidden=128, modes=8):
        super().__init__()
        self.anchor = Fiber(kernel, h)
        self.hidden = hidden
        self.register_buffer("modes", dct(h, modes + 1)[1:])
        self.register_buffer("freq", torch.tensor([0.063, 0.13, 0.27, 0.53]))
        self.encoder = nn.Sequential(nn.Linear(18, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.dynamics = mlp(38, hidden, 3, 3)
        self.inverse = mlp(10, 192, modes * 4, 4)

    def token(self, r):
        ph = (r[..., None] * self.freq).flatten(-2)
        return self.encoder(torch.cat([r / 26, ph.sin(), ph.cos()], -1))

    def interaction(self, z):
        r = local(z[..., :2] - z[..., 2:4], z[..., 4:6])
        return self.token(r)

    def forward(self, z, q, a, features=False):
        """Given the next free anchor q, predict the next full embedding."""
        x, b, t = z[..., :2], z[..., 2:4], z[..., 4:6]
        r = local(x - b, t)
        d = local(q - x, t)
        u = local(a, t)
        phi = self.token(r)
        f = torch.cat([phi, r / 26, d / 4.0, u * 4], -1)
        # Compact taper outside the observed bodies. It enforces zero
        # interaction far from the object without a contact label.
        taper = ((58.0 - r.abs().amax(-1, keepdim=True)) / 14.0).clamp(0, 1)
        y = self.dynamics(f) * taper
        c = y[..., 2] * 0.07
        out = torch.cat(
            (q, b + rot(2.5 * y[..., :2], t), rot(t, torch.stack((c.cos(), c.sin()), -1))), -1
        )
        return (out, phi) if features else out

    def inverse_dist(self, z, g, prior):
        t = z[..., 4:6]
        x0 = local(z[..., :2] - z[..., 2:4], t) / 35.0
        x1 = local(g[..., :2] - g[..., 2:4], t) / 35.0
        center = local(g[..., 2:4] - z[..., 2:4], t) / 35.0
        angle = local(g[..., 4:6], t)
        hist = local(prior, t) * 4.0
        y = self.inverse(torch.cat([x0, x1, center, angle, hist], -1))
        mean, logsd = y.chunk(2, -1)
        return mean.unflatten(-1, (len(self.modes), 2)), logsd.unflatten(
            -1, (len(self.modes), 2)
        ).clamp(-3, 2)

    def proposal(self, z, g, hist):
        mean, logsd = self.inverse_dist(z, g, hist[..., -1, :])
        a = rot(self.modes.T @ mean, z[..., None, 4:6])
        return a, logsd.exp()

    def rollout(self, z, hist, a, steps=None, all_steps=False):
        q = self.anchor.path(hist, a) + z[..., None, :2]
        states = []
        for k in range(steps or self.anchor.h):
            z = self.forward(z, q[..., k, :], a[..., k, :])
            if all_steps:
                states.append(z)
        return torch.stack(states, -2) if all_steps else z

    def loss(self, y, hist, a, steps):
        mean, logsd = self.inverse_dist(y[:, 0], y[:, -1], hist[:, -1])
        coeff = self.modes @ local(self.anchor.tangent(a), y[:, 0, None, 4:6])
        inv = (0.5 * ((coeff - mean) * torch.exp(-logsd)).square() + logsd).mean()
        pred = self.rollout(y[:, 0], hist, a, steps, True)
        target = y[:, 1 : steps + 1]
        # Jointly train the learned chart and the constrained rigid predictor.
        pos, ang = frame_loss(pred, target)
        delta = (pred[..., 2:4] - target[..., 2:4]).square().sum(-1)
        loss = (0.4 * pos + 0.6 * delta + 500 * ang + 0.04).sqrt().mean()
        code = F.smooth_l1_loss(self.interaction(pred), self.interaction(target), beta=0.2)
        return loss + code * 0.3 + 0.15 * inv, loss, code, inv

    def raw_config(self):
        return dict(h=self.anchor.h, hidden=self.hidden, modes=len(self.modes))


def setup_train(root):
    z = np.load(Path(root) / "pusht.optical.npy")
    index = Path(root) / "pusht_state.npz"
    if index.exists():
        with np.load(index) as data:
            e = Episodes(data["ep_len"], len(z), "pusht")
            action = data["action"]
    else:
        with Archive("pusht", root, prefix=len(z)) as db:
            e = db.episodes
            action = db.act
    kernel = fit_kernel(z[:, :2], action, e.windows(1, history=2), taps=3)
    ok = np.isfinite(z).all(1)
    # Filter absent detections for fitting only, never for policy scoring.
    invalid = np.r_[0, (~ok).cumsum()]

    def valid(rows):
        return rows[invalid[rows] == invalid[rows + 26]]

    return (
        kernel,
        z,
        action,
        valid(e.windows(25, history=2)),
        valid(e.windows(25, history=2, split="val")),
    )


def train(
    seed=0,
    steps=8000,
    bs=512,
    device="cpu",
    root="data",
    save="models/push_0.pt",
    hidden=128,
    modes=8,
    lr=0.0025,
    max_steps=12,
):
    start = time.monotonic()
    torch.manual_seed(seed)
    kernel, z, a, rows, val = setup_train(root)
    print("kernel", kernel, "n", len(rows), len(val), flush=True)
    model = Push(kernel, hidden=hidden, modes=modes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.05)
    z = torch.tensor(z, device=device)
    a = torch.tensor(a, device=device)
    rows = torch.tensor(rows, device=device)
    val = torch.tensor(np.random.default_rng(131).choice(val, 2048, replace=False), device=device)
    shifts = torch.arange(-2, 26, device=device)

    def batch(indices):
        i = indices[:, None] + shifts
        return z[i[:, 2:]], a[i[:, :2]], a[i[:, 2:-1]]

    log = []
    for s in range(steps):
        k = min(
            max_steps,
            1
            if s < steps * 0.25
            else 3
            if s < steps * 0.45
            else 6
            if s < steps * 0.7
            else max_steps,
        )
        y, hist, act = batch(rows[torch.randint(len(rows), (bs,), device=device)])
        loss, dyn, code, inv = model.loss(y, hist, act, k)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        if s % 500 == 0 or s == steps - 1:
            with torch.no_grad():
                yv, hv, av = batch(val)
                pred = model.rollout(yv[:, 0], hv, av, all_steps=True)
                pos, ang = frame_loss(pred, yv[:, 1:])
                rmse = pos.mean(0).sqrt()[[0, 4, 12, 24]].cpu().tolist()
                ae = ang[:, -1].mean().sqrt().item()
            row = dict(
                seed=seed,
                step=s,
                k=k,
                dyn=dyn.item(),
                inv=inv.item(),
                code=code.item(),
                rmse=rmse,
                angle=ae,
                seconds=time.monotonic() - start,
            )
            print(row, flush=True)
            log.append(row)
            if save:
                path = Path(save)
                path.parent.mkdir(exist_ok=True, parents=True)
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(
                    dict(
                        seed=seed,
                        steps=steps,
                        step=s,
                        model=state,
                        config=model.raw_config(),
                        log=log,
                    ),
                    path.with_suffix(".part"),
                )
                path.with_suffix(".part").replace(path)
    return model.eval()


def load(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Push(ck["model"]["anchor.kernel"].numpy(), **ck["config"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


class PushPolicy:
    """Search in the action fiber. Alternate scoring and refitting DCT path coefficients."""

    def __init__(
        self,
        net,
        mode="fiber",
        n=128,
        iters=6,
        seed=1900,
        penalty=0.08,
        bound=1.0,
        slack=0.0,
        edge=False,
        startup=0.0,
    ):
        self.net = net
        self.device = next(net.parameters()).device
        self.mode = mode
        self.n = n
        self.iters = iters
        self.seed = seed
        self.edge = edge
        self.startup = startup
        if edge:
            from .occlusion import Border

            self.border = Border()
        self.penalty = penalty
        self.bound = bound
        self.slack = slack
        self.meta = dict(
            model="Push",
            mode=mode,
            n=n,
            iters=iters,
            search_seed=seed,
            edge=edge,
            startup=startup,
            penalty=penalty,
            bound=bound,
            slack=slack,
            parameters=sum(p.numel() for p in net.parameters()),
        )
        self.missing = 0

    def __call__(self, obs):
        z, g = (observe("push_edge" if self.edge else "pusht", x) for x in (obs.current, obs.goal))
        missing = ~(np.isfinite(z).all(1) & np.isfinite(g).all(1))
        self.missing += int(missing.sum())
        self.meta["incomplete_plan_inputs"] = self.missing
        # An out-of-view pusher is possible in the dataset. Always return
        # a plan, even for such examples, and count any failure.
        fill = np.array([112.0, 112.0, 112.0, 112.0, 1.0, 0.0], np.float32)
        if self.edge:
            for v in (z, g):
                mask = ~np.isfinite(v[:, 0]) & np.isfinite(v[:, 2:]).all(1)
                if mask.any():
                    v[mask, :2] = self.border.estimate(v[mask])
        z = np.where(np.isfinite(z), z, fill)
        if not obs.replan:
            z[:, :2] += self.startup * obs.history[:, -1]
        g = np.where(np.isfinite(g), g, fill)
        data = [torch.as_tensor(x, device=self.device) for x in (z, g, obs.history)]
        return self.plan(*data).cpu().numpy()

    def plan(self, z, g, hist):
        model = self.net
        anchor = model.anchor
        delta = g[:, :2] - z[:, :2] - anchor.offset(hist)
        via, std = model.proposal(z, g, hist)
        length = anchor.h

        def projected(u):
            return anchor.project(u, delta, self.bound, 6)

        if self.mode == "linear":
            return projected(torch.zeros_like(via))
        if self.mode == "inverse":
            return projected(via)
        n = self.n
        if self.mode in ("unprojected", "raw"):
            return self.full_search(z, g, hist, via, std, delta)
        if self.mode == "uniform":
            via = torch.zeros_like(via)
            std = torch.ones_like(std) * 0.38
        b = len(z)
        noise = torch.Generator().manual_seed(self.seed)
        # Identical perturbations per start make candidate comparisons independent of batching.
        # Include the inverse proposal, the current elite mean, and a straight-line path.
        k = len(model.modes)
        eps = torch.randn(self.iters, n, k, 2, generator=noise).to(z)
        eps[:, 0] = 0
        slack_eps = torch.randn(self.iters, n, 2, generator=noise).to(z)
        slack_eps[:, 0] = 0
        mu = model.modes @ via
        scale = std.mean(-1, keepdim=True).expand(-1, -1, 2).contiguous().clamp(0.05, 0.75)
        best_score = z.new_full((b,), 1.0e12)
        best = projected(via)
        dmu = torch.zeros_like(delta)
        prior = mu
        weights = torch.linspace(1.0, 1.6, k, device=z.device)
        for i in range(self.iters):
            coeff = mu[:, None] + eps[i] * scale[:, None]
            free = delta[:, None] + dmu[:, None] + self.slack * slack_eps[i]
            plans = model.modes.T @ coeff
            plans = anchor.project(plans, free, bound=self.bound, iters=5)
            if i == 0:
                plans[:, 1] = projected(torch.zeros_like(via))
            plans[:, 2] = best
            cost = self.score(z, g, hist, plans)
            bias = (
                (model.modes @ plans - prior[:, None]).square() * weights[None, None, :, None]
            ).sum((-2, -1))
            cost = cost + self.penalty * bias
            v, idx = cost.topk(max(4, n // 10), largest=False)
            elite = plans.gather(1, idx[:, :, None, None].expand(-1, -1, length, 2))
            best = torch.where((v[:, 0] < best_score)[:, None, None], elite[:, 0], best)
            best_score = torch.minimum(best_score, v[:, 0])
            cs = model.modes @ elite
            mu = cs.mean(1)
            scale = cs.std(1) * 0.93 + 0.012
            if self.slack:
                dmu = elite.mean(1).flatten(1) @ anchor.B - delta
        return best

    def full_search(self, z, g, hist, via, std, delta):
        """Same forward model and count, full DCT including the DC mode.

        'raw' starts from zero. 'unprojected' starts from the same inverse
        proposal as the constrained search. Both optimize endpoint-changing
        coefficients freely after initialization, with no further projection.
        """
        model = self.net
        length = model.anchor.h
        basis = dct(length, len(model.modes) + 1).to(z)
        gen = torch.Generator().manual_seed(self.seed)
        n = self.n
        b = len(z)
        k = len(basis)
        eps = torch.randn(self.iters, n, k, 2, generator=gen).to(z)
        eps[:, 0] = 0
        if self.mode == "raw":
            best = torch.zeros_like(via)
            scale = z.new_full((b, k, 2), 0.4)
        else:
            best = model.anchor.project(via, delta, self.bound, 6)
            scale = std.mean(-1, keepdim=True).expand(-1, -1, 2).contiguous().clamp(0.05, 0.75)
            scale = torch.cat([scale.new_full((b, 1, 2), 0.35), scale], dim=1)
        mu = basis @ best
        best_score = z.new_full((b,), 1.0e12)
        prior = model.modes @ via
        weights = torch.linspace(1.0, 1.6, k - 1, device=z.device)
        for i in range(self.iters):
            coeff = mu[:, None] + eps[i] * scale[:, None]
            plans = (basis.T @ coeff).clamp(-self.bound, self.bound)
            plans[:, 1] = best
            cost = self.score(z, g, hist, plans)
            if self.mode != "raw":
                bias = (
                    (model.modes @ plans - prior[:, None]).square() * weights[None, None, :, None]
                ).sum((-2, -1))
                cost = cost + self.penalty * bias
            v, idx = cost.topk(max(4, n // 10), largest=False)
            elite = plans.gather(1, idx[:, :, None, None].expand(-1, -1, length, 2))
            best = torch.where((v[:, 0] < best_score)[:, None, None], elite[:, 0], best)
            best_score = torch.minimum(best_score, v[:, 0])
            cs = basis @ elite
            mu = cs.mean(1)
            scale = cs.std(1) * 0.93 + 0.012
        return best

    def score(self, z, g, hist, plans):
        b, n, L, d = plans.shape
        zh = z[:, None].expand(-1, n, -1)
        hh = hist[:, None].expand(-1, n, -1, -1)
        q = self.net.rollout(zh, hh, plans)
        pos, ang = frame_loss(q, g[:, None])
        pusher = (q[..., :2] - g[:, None, :2]).square().sum(-1)
        return pos + pusher + 650 * ang


def run_panel(
    path,
    mode="fiber",
    splits=("val",),
    device="cpu",
    n=128,
    iters=6,
    batch=50,
    seed=1900,
    penalty=0.08,
    slack=0.0,
    budget=50,
    history=True,
    tag=None,
    limit=None,
    bound=1.0,
    offset=25,
    commit=25,
    edge=False,
    startup=0.0,
):
    from .data import EVAL_SEEDS
    from .evaluate import evaluate, sha

    md = load(path, device)
    p = PushPolicy(
        md,
        mode,
        n,
        iters,
        seed=seed,
        penalty=penalty,
        bound=bound,
        slack=slack,
        edge=edge,
        startup=startup,
    )
    p.meta.update(
        ckpt=sha(path), seed=torch.load(path, map_location="cpu", weights_only=True)["seed"]
    )
    tag = tag or mode
    for split in splits:
        for ev in EVAL_SEEDS if split == "official" else (42,):
            p.missing = 0
            outfile = f"results/pusht/{tag}_s{p.meta['seed']}_{split}_e{ev}.json"
            print(outfile, flush=True)
            evaluate(
                p,
                "pusht",
                split=split,
                n=limit,
                seed=ev,
                batch=batch,
                budget=budget,
                d=offset,
                commit=commit,
                history=history,
                record=outfile,
            )
