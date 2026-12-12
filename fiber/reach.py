"""A jointly learned coasting coordinate and five-step residual predictor for Reacher."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .anchor import fit_kernel
from .data import EVAL_SEEDS, Archive
from .evaluate import evaluate, sha
from .vision import observe


def difference(q2, q1):
    d = q2 - q1
    return torch.stack((torch.atan2(d[..., 0].sin(), d[..., 0].cos()), d[..., 1]), -1)


class Coast(nn.Module):
    """Encode angles together with the predicted displacement left after controls stop.

    This extra coordinate is learned jointly at both ends, without velocity labels.
    Free dynamics translate angle-plus-coast by the integrated action response.
    The interaction module predicts changes in coast and small residuals.
    """

    def __init__(self, gain, hidden=96):
        super().__init__()
        self.reg = hidden
        self.register_buffer("gain", torch.as_tensor(gain, dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Linear(13, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        self.stepper = nn.Sequential(
            nn.Linear(15, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4),
        )
        self.lin = nn.Linear(12, 2, bias=False)

    @staticmethod
    def pose(q):
        w = q[..., 1:2]
        return torch.cat((w / 2, w.cos(), w.sin()), -1)

    def coast(self, q, h):
        p = self.pose(q)
        v = h.flatten(-2)
        # By construction, a resting arm with a zero control history has no drift.
        return 0.15 * (
            self.encoder(torch.cat((p, v), -1))
            - self.encoder(torch.cat((p, torch.zeros_like(v)), -1))
        )

    def step(self, q, c, a):
        p = self.pose(q)
        x = torch.cat((c / 0.15, a.flatten(-2)), -1)
        out = self.stepper(torch.cat((p, x), -1)) - self.stepper(
            torch.cat((p, torch.zeros_like(x)), -1)
        )
        cn = 0.15 * (out[..., :2] + self.lin(x))
        r = 0.022 * out[..., 2:]
        return q + (a.sum(-2) @ self.gain) + c - cn + r, cn, r

    def forward(self, q, h, actions, full=False):
        c = self.coast(q, h)
        states = [q]
        emb = [c]
        res = []
        for a in actions.split(5, dim=-2):
            q, c, r = self.step(q, c, a)
            states.append(q)
            emb.append(c)
            res.append(r)
        if full:
            return torch.stack(states, -2), torch.stack(emb, -2), torch.stack(res, -2)
        return q

    def loss(self, q, h, a):
        qp, cp, r = self.forward(q[:, 0], h, a, full=True)
        truth = self.coast(q[:, 1:], a.view(len(q), 5, 5, 2))
        d = difference(qp[:, 1:], q[:, 1:])

        def root(x):
            return (x.square() + 0.008**2).sqrt().mean()

        # In the predicted coasting chart, integrated control should almost
        # equal the change in the joint visual representation.
        c0 = cp[:, :1]
        sums = a.view(len(q), 5, 5, 2).sum(-2).cumsum(1) @ self.gain
        anchor = root(difference(q[:, :1] + c0 + sums, q[:, 1:] + truth))
        return root(d) + 0.35 * root(cp[:, 1:] - truth) + 0.10 * anchor + 0.06 * root(r), d


def train(seed=0, steps=4000, bs=1024, device="cpu", save=None, root="data"):
    save = Path(save or f"models/reach_{seed}.pt")
    save.parent.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t = time.monotonic()
    z = np.load(Path(root) / "reacher.optical.npy")
    with Archive("reacher", root, prefix=len(z)) as db:
        ep = db.episodes
        rows = ep.windows(25, history=5)
        val = rng.choice(ep.windows(25, history=5, split="val"), 4096, replace=False)
        # Unwrap locally to avoid an artificial impulse at +/- pi. Each
        # regression window is inside a single episode.
        kernel = fit_kernel(
            np.unwrap(z.astype(np.float64), axis=0), db.act, ep.windows(1, history=19), 20
        )
        a = torch.as_tensor(db.act[: len(z)], device=device)
    net = Coast(kernel.sum(0)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.002)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, steps, pct_start=0.07)
    z = torch.as_tensor(z, device=device)
    rows = torch.as_tensor(rows, device=device)
    val = torch.as_tensor(val, device=device)
    dq = torch.arange(0, 26, 5, device=device)
    da = torch.arange(-5, 25, device=device)

    def sample(idx, aug=False):
        q = z[idx[:, None] + dq]
        u = a[idx[:, None] + da]
        if aug:
            sign = torch.randint(2, (len(idx), 1, 1), device=device) * 2.0 - 1.0
            q = q * sign
            u = u * sign
        return q, u[:, :5], u[:, 5:]

    log = []
    for i in range(steps):
        idx = rows[torch.randint(len(rows), (bs,), device=device)]
        loss, d = net.loss(*sample(idx, True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        sch.step()
        if i % 500 == 0 or i == steps - 1:
            with torch.no_grad():
                vl, vd = net.loss(*sample(val))
                err = vd.abs().mean((0, 2)).cpu().numpy()
            rec = dict(
                step=i,
                loss=loss.item(),
                validation=vl.item(),
                mae=err.tolist(),
                seconds=time.monotonic() - t,
            )
            print(rec, flush=True)
            log.append(rec)
    torch.save(
        dict(model=net.state_dict(), seed=seed, steps=steps, log=log), save.with_suffix(".tmp")
    )
    save.with_suffix(".tmp").replace(save)


class ReachPolicy:
    def __init__(self, path, device="cpu", mode="fiber", duration=15, iters=4, landing=False):
        ck = torch.load(path, weights_only=True, map_location="cpu")
        self.net = Coast(ck["model"]["gain"])
        self.net.load_state_dict(ck["model"])
        self.net.to(device).eval()
        self.mode = mode
        self.landing = landing
        self.duration = duration
        self.iters = iters
        self.device = device
        self.meta = dict(
            model="Coast",
            mode=mode,
            device=device,
            duration=duration,
            iters=iters,
            landing=landing,
            ckpt=sha(path),
            seed=ck["seed"],
            parameters=sum(x.numel() for x in self.net.parameters()),
        )

    def __call__(self, obs):
        q, g = [
            torch.as_tensor(observe("reacher", rgb), device=self.device)
            for rgb in (obs.current, obs.goal)
        ]
        h = torch.as_tensor(obs.history, device=self.device)
        return self.plan(q, g, h).cpu().numpy()

    def plan(self, q, g, h):
        # Weighted minimum-norm right inverse on the predicted coasting
        # fiber. Leave the tail quiet for a low-drift second observation.
        d = self.duration
        win = torch.arange(25, device=q.device, dtype=q.dtype)
        w = torch.where(win < d, torch.sin(torch.pi * (win + 0.5) / d).clamp(0.35, 1.0), 0.0)
        weights = (w / w.sum())[None, :, None]
        inv = torch.inverse(self.net.gain)
        if self.landing:
            # At extreme flexion the demonstrated endpoint can be a
            # transient. Reserve the last move instead of aiming at rest.
            # Approximate one-step response in the 2.6-2.78 rad training bin.
            last = (g[:, 1].abs() - 2.68).clamp(0, 0.125) / 0.129
            last = last * g[:, 1].sign() * (g[:, 1].abs() > 2.74)
            g = g - torch.stack([0.010 * last, 0.129 * last], -1)
        coast = 0 if self.mode == "linear" else self.net.coast(q, h)
        delta = difference(g, q) - coast
        a = ((delta @ inv)[:, None] * weights).clamp(-1, 1)
        if self.mode != "fiber":
            return a
        for _ in range(self.iters):
            diff = difference(g, self.net(q, h, a))
            a = (a + (diff @ inv)[:, None] * weights).clamp(-1, 1)
        if self.landing:
            a[:, -1, 1] += last
            a = a.clamp(-1, 1)
        return a


def panel(
    path,
    device="cpu",
    mode="fiber",
    splits=("val",),
    history=True,
    tag=None,
    offset=25,
    budget=50,
    batch=5,
    limit=None,
    **opts,
):
    p = ReachPolicy(path, device=device, mode=mode, **opts)
    for split in splits:
        for ev in EVAL_SEEDS if split == "official" else (42,):
            out = f"results/reacher/{tag or mode}_s{p.meta['seed']}_{split}_e{ev}.json"
            print(out, flush=True)
            evaluate(
                p,
                "reacher",
                split=split,
                n=limit,
                seed=ev,
                batch=batch,
                d=offset,
                budget=budget,
                history=history,
                record=out,
            )
