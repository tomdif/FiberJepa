"""Learn periodic action coordinates from RGB and motor commands only.

An image maps to one unit vector per actuator. The predicted effect of a
command sum is a planar rotation. Commands near the start and end can have
different effects because velocity stores some of the motion. Estimate that
boundary correction from replay. Use one angular scale across actuators. No pose detector, RGB mask or angle labels.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import atomic_save, block
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_split import OUT, SEEDS, register

DATA = Path("scratch/v12_additional/reacher")
ROOT = OUT / "reacher/synchronized"
LAG = 16


def advance(z, theta):
    x, y = z.unbind(-1)
    c, s = theta.cos(), theta.sin()
    return torch.stack([x * c - y * s, y * c + x * s], -1)


def boundary(actions, indices):
    k = indices[..., None] - 1 - torch.arange(LAG, device=indices.device)
    rows = torch.arange(len(actions), device=k.device)[:, None, None]
    return actions[rows, k.clamp_min(0)] * (k >= 0).unsqueeze(-1)


class Harmonic(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            block(3, 32, 5, 2, 2),
            block(32, 48),
            block(48, 64, 3, 2),
            block(64, 64),
            block(64, 80, 3, 2),
            block(80, 32),
            nn.Flatten(),
            nn.Linear(32 * 49, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 4),
        )
        self.raw = nn.Parameter(torch.zeros(2))
        self.filter = nn.Parameter(
            torch.eye(2)[None] * torch.exp(-torch.arange(1, LAG + 1)[:, None, None] / 2.5)
        )

    def rate(self):
        return (0.10 + 0.23 * torch.sigmoid(self.raw.mean())).expand(2)

    def forward(self, x):
        h = x.reshape(-1, 56, 56, 3).permute(0, 3, 1, 2).float() / 127.5 - 1
        y = self.encoder(h).float().reshape(-1, 2, 2)
        return F.normalize(y, dim=-1, eps=0.01), y

    def predict(self, x, drive, tail):
        effect = drive + torch.einsum("bka,kad->bd", tail, self.filter)
        return advance(x, effect * self.rate())


def objective(net, images, sums, tail, mode, step):
    z, raw = net(images)
    a, b = z[::2], z[1::2]
    move = sums if mode != "shuffled" else sums.roll(1, 0)
    extra = tail if mode != "shuffled" else tail.roll(1, 0)
    with torch.autocast("cuda", enabled=False):
        if mode == "instant":
            extra = extra * 0
        pred = net.predict(a, move, extra)
        # A unitary map makes the forward and inverse distances identical.
        d = (pred - b).square().sum(-1)
        dist = (d + 0.0016).sqrt().mean()
        size = (raw.norm(dim=-1) - 1).square().mean()
        # Avoid collapse and duplication across actuators.
        flat = z.flatten(1)
        gram = flat.T @ flat / len(flat)
        reg = (gram - 0.5 * torch.eye(4, device=z.device)).square().sum() + flat.mean(0).square().sum()
        # Keep the initial angular scale fixed until the encoder has found
        # a non-constant solution. Subsequent gradients estimate it.
        # Relative error makes reducing a scale alone unprofitable.
        cost = dist * (0.215 / net.rate().mean()) + 0.015 * size + (0.14 if step < 900 else 0.012) * reg
        return cost, torch.stack(
            [
                dist.detach(),
                d[:, 0].mean().detach(),
                d[:, 1].mean().detach(),
                reg.detach(),
                *net.rate().detach(),
            ]
        )


def train(fit, mode, steps):
    torch.manual_seed(fit)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.125)
    torch.backends.cudnn.allow_tf32 = True
    data, ids = register("reacher")
    progress = read(DATA / "progress.json")
    assert progress == dict(processed=1024, split=data["base"])
    p = ROOT / f"{mode}_{fit}"
    p.mkdir(exist_ok=True, parents=True)
    model = Harmonic().cuda().to(memory_format=torch.channels_last)
    plan = dict(
        code=file_digest(Path(__file__)),
        panels=file_digest(OUT / "reacher/panels.json"),
        mode=mode,
        fit=fit,
        n=len(ids),
        updates=steps,
        batch=192,
        params=sum(x.numel() for x in model.parameters()),
        lag=LAG,
        observations="56px RGB from training only. Rotational prior, independent axes and a bounded gain. No fitted detector or simulator state.",
    )
    lock = p / "plan.json"
    if lock.exists():
        assert read(lock) == plan
    else:
        save_json(lock, plan)
    if (p / "done.json").exists():
        assert read(p / "done.json")["sha"] == file_digest(p / "model.pt")
        return
    x = np.load(DATA / "rgb.npy", "r").reshape(-1, 201, 112, 112, 3)
    u = np.load(DATA / "actions.npy", "r").reshape(-1, 201, 2)
    im = torch.empty(len(ids), 201, 56, 56, 3, device="cuda", dtype=torch.uint8)
    for j in range(0, len(ids), 8):
        src = torch.from_numpy(x[ids[j : j + 8]]).cuda().float()
        im[j : j + 8] = src.reshape(-1, 201, 56, 2, 56, 2, 3).mean((3, 5)).round().byte()
    u = torch.from_numpy(u[ids, :200]).float().cuda()
    prefix = F.pad(u.cumsum(1), (0, 0, 1, 0))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(params=model.encoder.parameters(), lr=0.001),
            dict(params=[model.raw, model.filter], lr=0.003, weight_decay=0.0),
        ],
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-5)
    tick = torch.cuda.Event(enable_timing=True)
    tick.record()
    agg = 0.0
    for k in range(1, steps + 1):
        n = plan["batch"]
        ix = torch.randint(len(im), (n,), device="cuda")
        gap = torch.randint(9, 125, (n,), device="cuda")
        t = (torch.rand(n, device="cuda") * (201 - gap)).long()
        end = t + gap
        indices = torch.stack([t, end], 1)
        pictures = im[ix[:, None], indices]
        drive = prefix[ix, end] - prefix[ix, t]
        start, finish = boundary(u[ix], indices).unbind(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, stats = objective(model, pictures, drive, start - finish, mode, k)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if k < 900:
            model.raw.grad = None
            model.filter.grad = None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.025, 1 / (1 + k)))
            for a, b in zip(ema.buffers(), model.buffers(), strict=True):
                a.copy_(b)
        agg = agg + stats
        if k % 200 == 0:
            print(stamp(), fit, mode, k, np.round(agg.cpu().numpy() / 200, 5), flush=True)
            agg = 0.0
    # Locate the circular cut from the least populated interval in training.
    with torch.no_grad():
        z = torch.cat([ema(part)[0] for part in im[:, ::8].flatten(0, 1).split(256)])
        q = torch.atan2(z[:, :, 1], z[:, :, 0]).cpu().numpy()
    centers = []
    density = []
    for c in q.T:
        hist, edges = np.histogram(c, bins=180, range=(-np.pi, np.pi))
        count = sum(np.roll(hist, j) for j in range(-6, 7))
        valley = np.flatnonzero(count == count.min())
        angle = edges[:-1] + np.pi / 180
        seam = float(np.angle(np.exp(1j * angle[valley]).mean()))
        centers.append(float(np.angle(-np.exp(1j * seam))))
        density.append([int(count.min()), int(count.max())])
    end_event = torch.cuda.Event(enable_timing=True)
    end_event.record()
    end_event.synchronize()
    out = p / "model.pt"
    atomic_save(out, dict(state=ema.state_dict(), config=plan))
    save_json(
        p / "done.json",
        dict(
            sha=file_digest(out),
            plan=file_digest(lock),
            centers=centers,
            density=density,
            rate=ema.rate().detach().cpu().tolist(),
            seconds=tick.elapsed_time(end_event) / 1000,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=SEEDS, required=True)
    p.add_argument("--mode", choices=["lag", "instant", "shuffled"], required=True)
    p.add_argument("--steps", type=int, default=4800)
    train(**vars(p.parse_args()))
