"""A compact visual JEPA with an action-conditioned predictor and direct goal inverse.

The learner reads short RGB sequences and executed actions from the cache. Episode
membership, task metadata and simulator state never enter the neural network.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_cache import file_digest, save_json


def block(ni, no, k=3, stride=1, pad=1):
    return nn.Sequential(nn.Conv2d(ni, no, k, stride, pad, bias=False), nn.BatchNorm2d(no), nn.SiLU())


class SpatialEncoder(nn.Module):
    """Learned spatial features with coordinates and a distributed image embedding."""

    def __init__(self, dim=256, points=24, visual="spatial"):
        super().__init__()
        self.cnn = nn.Sequential(
            block(3, 48, 4, 2, 1),
            block(48, 64, 4, 2, 1),
            block(64, 64),
            block(64, 96, 4, 2, 1),
            block(96, 128),
            block(128, 96),
        )
        self.keypoints = nn.Conv2d(96, points, 1)
        self.readout = nn.Sequential(
            block(96, 48, 4, 2, 1), nn.Flatten(), nn.Linear(48 * 7 * 7, 256), nn.LayerNorm(256)
        )
        ax = torch.linspace(-1.0, 1.0, 14)
        xy = torch.stack(torch.meshgrid(ax, ax, indexing="ij"), dim=-1).reshape(-1, 2)
        self.register_buffer("basis", torch.cat((xy, xy.square()), -1))
        self.local = None
        if visual != "spatial":
            from .omni_v12_coherence import LocalReadout

            self.local = LocalReadout(visual)
        width = 256 + points * 4 + (128 if self.local is not None else 0)
        self.mix = nn.Sequential(nn.Linear(width, dim), nn.LayerNorm(dim))

    def forward(self, rgb):
        x = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if self.local is None:
            y = self.cnn(x)
        else:
            fine = self.cnn[2](self.cnn[1](self.cnn[0](x)))
            local = self.local(fine)
            y = self.cnn[5](self.cnn[4](self.cnn[3](fine)))
        weights = self.keypoints(y).flatten(2).float().softmax(-1)
        with torch.autocast(device_type=y.device.type, enabled=False):
            coords = weights @ self.basis
        features = [self.readout(y).float(), coords.flatten(1) * 5]
        if self.local is not None:
            features.append(local)
        return self.mix(torch.cat(features, 1)).float()


def mlp(d_in, d_out, width):
    return nn.Sequential(
        nn.Linear(d_in, width),
        nn.LayerNorm(width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.LayerNorm(width),
        nn.SiLU(),
        nn.Linear(width, d_out),
    )


class DirectJEPA(nn.Module):
    def __init__(self, axes=5, chunk=6, dim=256, history=3, visual="spatial"):
        super().__init__()
        self.axes, self.chunk, self.history = axes, chunk, history
        self.encoder = SpatialEncoder(dim, visual=visual)
        self.inverse = mlp(3 * dim + axes * history, chunk * axes, 768)
        self.predict = mlp(dim + (chunk + history) * axes, dim, 512)

    def commands(self, z, goal, prev):
        inp = torch.cat((z, goal, goal - z, prev.flatten(1) * 3), -1)
        return self.inverse(inp).float().reshape(-1, self.chunk, self.axes).tanh()

    def next_state(self, z, actions, prev):
        inp = torch.cat((z, actions.flatten(1) * 3, prev.flatten(1) * 3), dim=1)
        return F.layer_norm(z + self.predict(inp).float(), (z.size(1),))


def batch(cache, rng, model, n, dev, goal_max, history_drop, arrival=0.0, layout=None):
    images, actions = cache
    k, h = model.chunk, model.history
    if layout is None:
        eps = rng.integers(len(images), size=n)
        t = rng.integers(0, images.shape[1] - goal_max, size=n)
    else:
        offsets, lengths = layout
        eps = rng.integers(len(lengths), size=n)
        t = rng.integers(0, lengths[eps] - goal_max)
    gap = rng.integers(k, goal_max + 1, size=n)
    gap[rng.random(n) < 0.35] = min(25, goal_max)
    if arrival:
        near = rng.random(n) < arrival
        gap[near] = rng.integers(0, k, size=near.sum())
    grid = np.stack((t, t + k, t + gap), axis=1)
    prev_idx = t[:, None] + np.arange(-h, 0)[None]
    y = t[:, None] + np.arange(k)[None]
    if layout is None:
        obs = images[eps[:, None], grid]
        prev = actions[eps[:, None], np.maximum(0, prev_idx)].copy()
        future = actions[eps[:, None], y]
    else:
        base = offsets[eps, None]
        obs = images[base + grid]
        prev = actions[base + np.maximum(0, prev_idx)].copy()
        future = actions[base + y]
    prev[prev_idx < 0] = 0
    prev[rng.random(n) < history_drop] = 0
    # Preserve the real action sequence for the predictor. For the inverse only,
    # request zero increments once the sampled goal has already been reached.
    desired = future.copy()
    desired[np.arange(k)[None] >= gap[:, None]] = 0.0
    return tuple(
        torch.from_numpy(np.ascontiguousarray(x)).to(dev, non_blocking=True)
        for x in (obs, prev, future, desired)
    )


def joint_loss(
    model,
    images,
    history,
    actions,
    forward_weight=0.25,
    local_weight=0.35,
    noise=0.0,
    desired=None,
    cumulative=0.0,
):
    if desired is None:
        desired = actions
    if noise > 0:
        shape = (len(images), 1, 1, 1, 3)
        gain = torch.empty(shape, device=images.device).uniform_(1 - noise, 1 + noise)
        offset = torch.empty(shape, device=images.device).uniform_(-noise, noise)
        images = (images * gain + offset * 64).clamp(0, 255)
    z, z_next, goal = model.encoder(images.flatten(0, 1)).reshape(len(images), 3, -1).unbind(1)
    pred_action = model.commands(z, goal, history)
    pred_near = model.commands(z, z_next, history)
    future = model.next_state(z, actions, history)
    with torch.autocast(device_type=images.device.type, enabled=False):

        def action_cost(x, target):
            cost = F.smooth_l1_loss(x, target, beta=0.16) + 0.5 * F.smooth_l1_loss(
                x.mean(1), target.mean(1), beta=0.10
            )
            if cumulative:
                cost = cost + cumulative * F.smooth_l1_loss(x.cumsum(1), target.cumsum(1), beta=0.32)
            return cost

        inverse = action_cost(pred_action, desired)
        local = action_cost(pred_near, actions)
        # Instance discrimination separates futures, even when the scene changes little.
        target = F.normalize(z_next.detach(), dim=-1)
        score = F.normalize(future, dim=-1) @ target.T
        ids = torch.arange(len(z), device=z.device)
        forward = (1.0 - score.diagonal().mean()) + 0.1 * F.cross_entropy(score / 0.07, ids)
        spread = F.relu(0.5 - z.std(dim=0, unbiased=False)).mean()
        total = inverse + local_weight * local + forward_weight * (forward + 0.1 * spread)
        err = (pred_action - desired).abs().mean()
        accuracy = (score.argmax(1) == ids).float().mean()
        stats = torch.stack((total.detach(), err.detach(), forward.detach(), accuracy.detach()))
    return total, stats


def atomic_save(path, data):
    temp = path.with_suffix(".partial")
    torch.save(data, temp)
    os.replace(temp, path)


def train(a):
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index = json.loads(a.index.read_text())
    progress = json.loads((a.cache / "progress.json").read_text())
    if progress != {"split": file_digest(a.index), "processed": len(index["splits"]["train"])}:
        raise RuntimeError("Wait for verified, complete replay")
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.15, dev.index)
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed + 9145)
    images = np.load(a.cache / "rgb.npy", mmap_mode="r")
    actions = np.load(a.cache / "actions.npy", mmap_mode="r")
    layout = None
    if "lengths" in index:
        lengths = np.asarray(index["lengths"], dtype=np.int64)
        if (
            len(lengths) != progress["processed"]
            or min(lengths) <= a.gap
            or lengths.sum() != len(images)
            or len(actions) != len(images)
        ):
            raise ValueError("Invalid packed episodes")
        layout = (lengths.cumsum() - lengths, lengths)
    elif images.shape[:2] != (progress["processed"], 201) or actions.shape[:2] != (len(images), 200):
        raise ValueError("Invalid replay dimensions")
    cfg = dict(axes=actions.shape[-1], chunk=a.chunk)
    if getattr(a, "visual", "spatial") != "spatial":
        cfg["visual"] = a.visual
    model = DirectJEPA(**cfg).to(dev, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, fused=dev.type == "cuda")
    meta = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "out"},
        "index_sha256": progress["split"],
        "source_sha256": file_digest(Path(__file__)),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    if "visual" in cfg:
        meta["visual_source_sha256"] = file_digest(Path(__file__).with_name("omni_v12_coherence.py"))
    record = out / "run.json"
    if record.exists() and json.loads(record.read_text()) != meta:
        raise ValueError("Run ID already exists with a different configuration")
    save_json(record, meta)
    resume = out / "training.pt"
    start = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise RuntimeError("Stale optimizer state")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        start = state["step"]
        rng.bit_generator.state = state["rng"]
        torch.random.set_rng_state(state["cpu"])
        if dev.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], device=dev)
        del state
    print("Training", meta, "from", start, flush=True)
    t0 = time.monotonic()
    block_stats = torch.zeros(4, device=dev)
    count = 0
    for step in range(start + 1, a.steps + 1):
        warm = min(200, max(1, a.steps // 10))
        mult = (
            step / warm
            if step < warm
            else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm)))
        )
        opt.param_groups[0]["lr"] = a.lr * mult
        obs, prev, future, desired = batch(
            (images, actions), rng, model, a.batch, dev, a.gap, a.drop, a.arrival, layout
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            cost, stats = joint_loss(
                model, obs, prev, future, a.forward, a.local, a.noise, desired, a.cumulative
            )
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(model.parameters()), max(0.015, 1 / (1.0 + step))
            )
            for x, y in zip(ema.buffers(), model.buffers(), strict=True):
                if x.is_floating_point():
                    x.lerp_(y, max(0.03, 1 / (1.0 + step)))
                else:
                    x.copy_(y)
            block_stats += stats
        count += 1
        if step % 100 == 0 or step == a.steps or step == start + 1:
            values = (block_stats / count).tolist()
            if not all(math.isfinite(v) for v in values):
                raise FloatingPointError(f"Nonfinite loss at {step}")
            row = dict(
                step=step,
                loss=values[0],
                action_mae=values[1],
                latent_loss=values[2],
                retrieval=values[3],
                steps_per_second=(step - start) / (time.monotonic() - t0),
            )
            with (out / "training.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
            print(row, flush=True)
            block_stats.zero_()
            count = 0
        if step % a.interval == 0 or step == a.steps:
            dst = out / f"model_{step}.pt"
            atomic_save(dst, dict(meta=meta, step=step, cfg=cfg, state=ema.state_dict()))
            atomic_save(
                resume,
                dict(
                    meta=meta,
                    step=step,
                    model=model.state_dict(),
                    ema=ema.state_dict(),
                    opt=opt.state_dict(),
                    rng=rng.bit_generator.state,
                    cpu=torch.random.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
                ),
            )
            print("Saved", dst, flush=True)
    save_json(out / "done.json", dict(step=a.steps, sha256=file_digest(out / f"model_{a.steps}.pt")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("/dev/shm/omni_v12_cube"))
    p.add_argument("--index", type=Path, default=Path("results/multimodal/omni_v12/cube/index.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--visual", choices=["spatial", "coherence", "mean"], default="spatial")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=6)
    p.add_argument("--gap", type=int, default=30)
    p.add_argument("--drop", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.0007)
    p.add_argument("--noise", type=float, default=0.03)
    p.add_argument("--forward", type=float, default=0.25)
    p.add_argument("--local", type=float, default=0.35)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--interval", type=int, default=1000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--arrival", type=float, default=0.0)
    p.add_argument("--cumulative", type=float, default=0.0)
    a = p.parse_args()
    if not 0 <= a.arrival < 1 or not 0 <= a.drop <= 1 or a.cumulative < 0:
        p.error("Invalid history, stopping or cumulative loss weight")
    if not 1 <= a.chunk <= a.gap <= 200 or a.chunk > 25 or min(a.batch, a.steps, a.interval) < 1:
        p.error("Invalid batch, chunk, interval or horizon")
    train(a)


if __name__ == "__main__":
    main()
