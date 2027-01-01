"""Control with no JEPA prediction loss in either fitting stage.

Fit a latent chart in command units by exploiting the change of constraint
between an open and closed grasp. Integrate the wrist from a common start,
anchor height at inferred closures and releases, and tie the object's motion
to the wrist only in the closed interval. These are noisy constraints from
actions. They never use simulator state, contacts, depth or segmentation.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA, atomic_save, mlp
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_split import OUT, SEEDS, register


def schedule(u):
    # Estimate transition times in broad windows from smoothed jaw commands.
    # The demonstration set contains repeated pick and return cycles.
    g = u[..., 4]
    smooth = np.lib.stride_tricks.sliding_window_view(
        np.pad(g, ((0, 0), (2, 2)), mode="edge"), 5, axis=1
    ).mean(-1)
    landmarks = []
    for j, center in enumerate([23, 67, 111, 155, 198]):
        t = np.arange(max(0, center - 7), min(center + 8, g.shape[1]))
        first = (smooth[:, t] > 0.17) if not j % 2 else (smooth[:, t] < 0.16)
        landmarks.append(np.where(first.any(1), t[first.argmax(1)], center))
    return np.stack(landmarks, 1)


def charts(u):
    n, h, axes = u.shape
    assert h == 200 and axes == 5
    knots = schedule(u)
    i = np.arange(n)
    # Locally, ascent carries a small systematic transverse command.
    # Estimate the average bias on repeated returns to the same object.
    raw = np.pad(u[:, :, :3].astype(float).cumsum(1), ((0, 0), (1, 0), (0, 0)))
    q = knots[:, 1:4]
    drift = np.median((raw[i, q[:, 2]] - raw[i, q[:, 0]]) / (q[:, 2] - q[:, 0])[:, None], 0)
    a = u[:, :, :3] - drift
    repeat = np.arange(h)[None] >= q[:, :1]
    rise = repeat & (a[:, :, 2] > 0.65)
    fall = repeat & (a[:, :, 2] < -0.55)
    axis = a[rise].mean(0) - a[fall].mean(0)
    slope = axis[:2] / axis[2]
    a[:, :, :2] -= a[:, :, 2:3] * slope
    total = np.pad(a.cumsum(1), ((0, 0), (1, 0), (0, 0)))
    seq = np.arange(h + 1)[None]
    palm = total.copy()
    z0 = -np.median(total[i, knots[:, 0], 2])
    palm[:, :, 2] += z0
    ground = np.zeros((n, h + 1))
    switch = np.zeros_like(ground)
    for j in range(5):
        edge = knots[:, j]
        prev = knots[:, j - 1] if j else np.zeros_like(edge)
        m = np.clip((seq - prev[:, None]) / np.maximum(1, edge - prev)[:, None], 0, 1)
        z = palm[i, edge, 2]
        if j:
            z = z - palm[i, prev, 2]
            if j % 2:
                switch += (seq >= prev[:, None] + 3) & (seq < edge[:, None] + 2)
        ground += z[:, None] * m
    palm[:, :, 2] -= ground
    palm[:, :, 2] = palm[:, :, 2].clip(0)
    # The visible block remains fixed between release and re-grasp.
    # Average the inferred position on the two sides of this interval.
    block = palm.copy()
    for j in (0, 2, 4):
        edge = knots[:, j]
        prev = knots[:, j - 1] if j else np.zeros_like(edge)
        v = palm[i, edge, :2]
        if j:
            v = 0.5 * (v + palm[i, prev, :2])
        stationary = (seq >= prev[:, None]) & (seq <= edge[:, None] + 4)
        block[:, :, :2] = np.where(stationary[:, :, None], v[:, None], block[:, :, :2])
        block[:, :, 2] = np.where(stationary, 0, block[:, :, 2])
    # From the last transition on, the clip can end before visible closure.
    return np.concatenate((palm, block, switch[:, :, None]), axis=2).astype(np.float32), dict(
        drift=drift.tolist(), slope=slope.tolist(), z0=float(z0), mean=knots.mean(0).tolist()
    )


class Tether(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.actor = DirectJEPA(**cfg)
        self.readout = mlp(256, 7, 384)

    def project(self, z):
        v = self.readout(z)
        return torch.cat((v[:, :6] * 5, v[:, 6:]), 1)


def train(seed, steps):
    torch.manual_seed(seed + 988)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.09)
    torch.backends.cudnn.allow_tf32 = True
    root = OUT / "cube"
    folder = root / f"chart_only_{seed}"
    folder.mkdir(exist_ok=True)
    panels, ids = register("cube")
    checkpoint = root / f"inverse_{seed}/model_5000.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["meta"]["split"] == file_digest(root / "panels.json") and state["meta"]["seed"] == seed
    assert state["meta"]["forward"] == 0.0
    cache = Path(state["meta"]["cache"])
    assert read(cache / "progress.json")["split"] == panels["base"]
    rgb = np.load(cache / "rgb.npy", mmap_mode="r")
    u = np.load(cache / "actions.npy", mmap_mode="r")[ids]
    y, physics = charts(u)
    model = Tether(state["cfg"])
    model.actor.load_state_dict(state["state"])
    model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(params=model.actor.parameters(), lr=0.00014),
            dict(params=model.readout.parameters(), lr=0.001),
        ],
        weight_decay=0.01,
        fused=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 1e-5)
    meta = dict(
        source=file_digest(Path(__file__)),
        base=file_digest(checkpoint),
        split=file_digest(root / "panels.json"),
        n=len(ids),
        seed=seed,
        updates=steps,
        batch=144,
        params=sum(v.numel() for v in model.parameters()),
        physics=physics,
    )
    lock = folder / "run.json"
    if lock.exists():
        assert read(lock) == meta
    else:
        save_json(lock, meta)
    if (folder / "done.json").exists():
        assert read(folder / "done.json")["sha"] == file_digest(folder / "model.pt")
        return
    print(stamp(), "anchors", physics, flush=True)
    rng = np.random.default_rng(seed + 76)
    for k in range(1, steps + 1):
        n = meta["batch"]
        e = rng.integers(len(y), size=n)
        t = rng.integers(194, size=n)
        positions = np.stack([t, t + 6], 1)
        frames = rgb[ids[e, None], positions]
        obs = torch.from_numpy(frames.reshape(n * 2, 112, 112, 3)).cuda(non_blocking=True)
        targets = torch.from_numpy(y[e[:, None], positions].reshape(2 * n, 7)).cuda(non_blocking=True)
        a = torch.from_numpy(u[e[:, None], t[:, None] + np.arange(6)]).cuda(non_blocking=True)
        prev = u[e[:, None], (t[:, None] + np.arange(-3, 0)).clip(0)].copy()
        prev[(t < 3) | (rng.random(n) < 0.5)] = 0
        prev = torch.from_numpy(prev).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model.actor.encoder(obs)
            x, goal = z[::2], z[1::2]
            est = model.project(z).float()
            ahead = model.actor.next_state(x, a, prev)
            inverse = model.actor.commands(x, goal, prev)
            future = model.project(ahead).float()

        def error(x, y):
            return F.smooth_l1_loss(x, y, beta=0.42)

        motion = error(est[:, :6], targets[:, :6])
        relative = error(est[:, :3] - est[:, 3:6], targets[:, :3] - targets[:, 3:6])
        close = F.binary_cross_entropy_with_logits(est[:, 6], targets[:, 6])
        after = error(future[:, :6], targets[1::2, :6])
        pred = (1 - F.cosine_similarity(ahead, goal.detach())).mean()
        inv = error(inverse, a)
        loss = motion + 0.55 * relative + 0.0 * after + 0.3 * close + 0.0 * pred + 0.3 * inv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.023, 1 / (1 + k)))
            for a1, a2 in zip(ema.buffers(), model.buffers(), strict=True):
                a1.copy_(a2)
        if k == 1 or k % 200 == 0:
            print(
                stamp(),
                seed,
                k,
                torch.stack([loss, motion, relative, close, after, pred, inv]).detach().cpu().tolist(),
                flush=True,
            )
    out = folder / "model.pt"
    atomic_save(out, dict(state=ema.state_dict(), cfg=state["cfg"], meta=meta))
    save_json(folder / "done.json", dict(sha=file_digest(out), plan=file_digest(lock)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=SEEDS, required=True)
    p.add_argument("--steps", type=int, default=2800)
    args = p.parse_args()
    train(args.fit, args.steps)
