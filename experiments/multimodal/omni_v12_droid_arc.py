"""Goal-pair displacement learning in DROID. Auxiliary measured-motion regime.

A difference of two single-image functions must vanish on the diagonal, reverse
sign under swapping and telescope over a path. A second head estimates the
departure of a physical path from its chord. JEPA prediction targets an embedding
of the future camera frame from the first embedding and the measured trajectory.
"""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_droid_path_cache import (
    CACHE,
    CLIPS,
    OUT,
    SHARDS,
    SIZE,
    digest,
    identity,
    load,
    save,
)

SCALE = [0.15, 0.15, 0.12, 0.60, 0.60, 0.60, 0.8]
BIN = 6
T = 36
SEEDS = [3072, 3073, 3074]


def cnn(i, o, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, (k - 1) // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True)
    )


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(cnn(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.silu(x + self.f(x))


def mlp(i, o, h):
    return nn.Sequential(
        nn.Linear(i, h), nn.LayerNorm(h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o)
    )


class Arc(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor(SCALE))
        self.register_buffer("t", torch.linspace(1 / BIN, 1, BIN)[None, :, None])
        self.cnn = nn.Sequential(
            cnn(3, 32, 5, 2),
            cnn(32, 48, 3, 2),
            Block(48),
            cnn(48, 96, 3, 2),
            Block(96),
            cnn(96, 128, 3, 2),
            Block(128),
            Block(128),
            cnn(128, 32, 1),
        )
        self.read = nn.Sequential(nn.Flatten(), nn.Linear(32 * 36, 256), nn.LayerNorm(256))
        self.potential = mlp(256, 7, 256)
        self.arc = mlp(256 * 3, 7 * BIN, 512)
        self.forward_effect = mlp(256 + 7 * BIN, 256, 512)

    def embed(self, pixels):
        x = pixels.reshape(-1, SIZE, SIZE, 3).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if self.training:
            # Both endpoints have the same camera.
            gain = 1 + 0.085 * torch.randn((len(pixels), 1, 1, 1, 1), device=x.device)
            offset = 0.08 * torch.randn((len(pixels), 1, 3, 1, 1), device=x.device)
            x = (x.unflatten(0, (-1, 2)) * gain + offset).flatten(0, 1)
        return self.read(self.cnn(x)).unflatten(0, (-1, 2))

    def estimate(self, z):
        a, b = z.unbind(1)
        chord = self.potential(b) - self.potential(a)
        curve = self.arc(torch.cat([a, b, b - a], dim=1)).reshape(-1, BIN, 7)
        return chord, self.t * chord[:, None] + curve

    def forward(self, pixels):
        chord, curve = self.estimate(self.embed(pixels))
        return chord * self.scale, curve * self.scale

    def objective(self, pixels, targets, jepa):
        z = self.embed(pixels)
        c, p = self.estimate(z)
        gt = targets / self.scale

        def distance(x, y):
            xyz = torch.linalg.vector_norm(x[..., :3] - y[..., :3], dim=-1)
            return xyz.mean() + 0.23 * (x[..., 3:] - y[..., 3:]).abs().mean()

        inv = distance(c, gt[:, -1]) + 0.7 * distance(p[:, -1], gt[:, -1]) + distance(p, gt)
        if not jepa:
            return inv
        a, b = z.unbind(1)
        dz = self.forward_effect(torch.cat([a, gt.flatten(1)], dim=1))
        predicted = F.normalize(dz, dim=-1)
        target = F.normalize((b - a).detach(), dim=-1)
        logits = predicted.float() @ target.float().T / 0.11
        nce = F.cross_entropy(logits, torch.arange(len(b), device=b.device))
        return inv + 0.15 * nce + 0.25 * (1 - F.cosine_similarity(a + dz, b.detach())).mean()


def dataset_index(numbers):
    rows = []
    seen = set()
    ban = {identity(r["episode_path"]) for r in load(CLIPS)}
    for nr in numbers:
        for e in load(OUT / f"cache_{nr:02}.json")["episodes"]:
            sid = e["id"]
            assert sid not in ban and sid not in seen
            seen.add(sid)
            for i, k in e["views"]:
                rows.append((nr, e["split"], sid, i, k))
    return rows


def read_video(row):
    nr, s, sid, i, k = row
    with np.load(CACHE / "cache" / f"{nr:02}" / s / f"{sid}.npz") as f:
        return f[f"v{i}"], f["pose"][:k]


def diff(pose):
    from scipy.spatial.transform import Rotation

    ret = np.diff(pose, axis=0)
    r = Rotation.from_euler("xyz", pose[:, 3:6])
    ret[:, 3:6] = (r[1:] * r[:-1].inv()).as_euler("xyz")
    return ret


class Data:
    def __init__(self, rows):
        train = [r for r in rows if r[1] == "train"]
        n = sum(r[-1] for r in train)
        self.rgb = np.empty((n, SIZE, SIZE, 3), np.uint8)
        self.delta = np.zeros((n, 7), np.float32)
        self.span = []
        start = 0
        for i, row in enumerate(train):
            x, p = read_video(row)
            end = start + len(p)
            assert len(x) == len(p) == row[-1]
            self.rgb[start:end] = x
            self.delta[start + 1 : end] = np.cumsum(diff(p), axis=0)
            self.span.append([start, len(p) - T])
            start = end
            if (i + 1) % 2500 == 0:
                print("read", i + 1, start, flush=True)
        self.span = np.array(self.span)
        print("training", n, "frames", len(train), "views", len(set(r[2] for r in train)), "episodes")

    def batch(self, n, rng):
        start, span = self.span[rng.integers(len(self.span), size=n)].T
        t = start + rng.integers(span)
        frames = self.rgb[np.stack([t, t + T], 1)]
        actions = self.delta[t[:, None] + np.arange(T // BIN, T + 1, T // BIN)] - self.delta[t, None]
        return torch.from_numpy(frames).cuda(non_blocking=True), torch.from_numpy(actions).cuda(
            non_blocking=True
        )


def validation(rows, partition="dev"):
    pixels = []
    gt = []
    ids = []
    for row in rows:
        if row[1] != partition or row[3] != 0:
            continue
        x, p = read_video(row)
        # One deterministic physical segment per recording. Do not select by motion.
        start = int(row[2][8:16], 16) % (len(x) - T)
        pixels.append(x[[start, start + T]])
        gt.append(diff(p[start : start + T + 1]))
        ids.append(row[2])
    return torch.from_numpy(np.stack(pixels)), np.stack(gt), ids


def path(chord, curve, mix=1.0, gain=1.0):
    linear = chord[:, None, :] * (np.arange(1, BIN + 1)[None, :, None] / BIN)
    anchors = gain * ((1 - mix) * linear + mix * curve)
    increments = np.diff(anchors, axis=1, prepend=np.zeros_like(anchors[:, :1]))
    return np.repeat(increments, T // BIN, axis=1) / (T // BIN)


def score(acts, gt):
    # Vectorized recurrence, validated against upstream separately.
    x = np.pad(acts[..., :3].astype(float).cumsum(1), ((0, 0), (1, 0), (0, 0)))
    y = np.pad(gt[..., :3].astype(float).cumsum(1), ((0, 0), (1, 0), (0, 0)))
    d = np.linalg.norm(x[:, :, None] - y[:, None, :], axis=-1)
    h = np.linalg.norm(y, axis=-1).max(1)
    d[:, 0] = np.maximum.accumulate(d[:, 0], axis=1)
    d[:, :, 0] = np.maximum.accumulate(d[:, :, 0], axis=1)
    for i in range(1, T + 1):
        for j in range(1, T + 1):
            m = np.minimum(np.minimum(d[:, i - 1, j - 1], d[:, i - 1, j]), d[:, i, j - 1])
            d[:, i, j] = np.maximum(d[:, i, j], m)
    return np.where(h > 1e-9, 1 - d[:, -1, -1] / np.maximum(h, 1e-9), np.nan), h


@torch.no_grad()
def assess(net, valid):
    net.eval()
    images, gt, ids = valid
    c, p = map(torch.cat, zip(*(net(x.cuda()) for x in images.split(128))))
    c, p = c.cpu().numpy(), p.cpu().numpy()
    vals = {}
    for m in [0.0, 0.5, 1.0]:
        a = path(c, p, m)
        sr, h = score(a, gt)
        active = h >= 0.08
        vals[str(m)] = {
            "n": int(active.sum()),
            "all": float(np.nanmean(sr)),
            "moving": float(np.mean(sr[active])),
            "error": float(np.linalg.norm((a - gt)[..., :3].sum(1), axis=1).mean()),
        }
    net.train()
    return vals


def train(data, valid, config, root, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Arc().to("cuda", memory_format=torch.channels_last)
    n = config["steps"]
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.015, fused=True)
    tick = time.monotonic()
    cum = 0.0
    for step in range(1, n + 1):
        lr = 0.001 * min(step / 350.0, 1.0) * (0.06 + 0.94 * math.cos(0.5 * math.pi * step / n) ** 2)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = data.batch(config["batch"], rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = net.objective(x, y, config["jepa"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        cum = cum + loss.detach()
        if step % 250 == 0 or step in (1, n):
            avg = cum.item() / (250 if step % 250 == 0 and step > 250 else 249 if step == 250 else step % 250)
            assert np.isfinite(avg)
            print(seed, step, "loss", round(avg, 4), "sec", round(time.monotonic() - tick, 1))
            cum = 0.0
        if step in (1, 500, n) or step % 1500 == 0:
            scores = assess(net, valid)
            print(
                "dev",
                step,
                {k: round(v["moving"] * 100, 2) for k, v in scores.items()},
                "all",
                round(scores["1.0"]["all"] * 100, 2),
            )
            ck = root / f"s{seed}_{step}.pt"
            if step > 1:
                torch.save(dict(state=net.state_dict(), seed=seed, step=step), ck)
            save(
                ck.with_suffix(".json"),
                dict(
                    step=step,
                    seed=seed,
                    evaluation=scores,
                    weights=digest(ck) if step > 1 else None,
                    seconds=time.monotonic() - tick,
                    params=sum(p.numel() for p in net.parameters()),
                    peak=int(torch.cuda.max_memory_allocated()),
                ),
            )


def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    nums = SHARDS[: args.count]
    rows = dataset_index(nums)
    valid = validation(rows)
    root = OUT / args.name
    config = dict(
        steps=args.steps,
        batch=args.batch,
        seeds=args.seeds,
        jepa=not args.inverse,
        source=digest(Path(__file__)),
        indexes={str(nr): digest(OUT / f"cache_{nr:02}.json") for nr in nums},
        dev=valid[2],
        labels="measured Cartesian and gripper displacement, no calibration",
    )
    plan = root / "plan.json"
    assert not plan.exists()
    save(plan, config)
    data = Data(rows)
    for seed in args.seeds:
        train(data, valid, config, root, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--inverse", action="store_true")
    main(p.parse_args())
