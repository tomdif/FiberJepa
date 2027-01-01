"""Learn from counterfactual missed grasps in Cube replay.

A held-out Cube after a disturbance may be on the table with a closed hand in
midair. Simulate this visual mismatch by replacing the red pixels of an
expert carry with a stationary block from a different training start. The
grasp-independent flow target for this block is zero. The arm follows the
same recorded commands. The color cue is specific to the training camera.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import atomic_save
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_split import OUT, SEEDS, register
from .omni_v12_pfi_tether import Tether, charts


def redness(p):
    return (p[..., 0].float() - p[..., 2].float() > 23) & (p[..., 0].float() - p[..., 1].float() > 23)


def detach_block(x, y, reference, goal, static):
    # The same stationary patch goes into both images. Occluding pixels
    # dominated by the arm are protected when they cover the new location.
    occupied = redness(x)
    clean = torch.where(occupied[..., None], static[None], x)
    change = (clean.float() - static).abs().amax(-1)
    mask = redness(reference).repeat_interleave(2, 0)
    show = mask & (change < 50)
    bg = torch.where(show[..., None], reference.repeat_interleave(2, 0), clean)
    # Reject a pair when the stationary patch would be invisible.
    visible = show.flatten(1).sum(1).view(-1, 2).amin(1) >= 24
    accept = visible.repeat_interleave(2)
    labels = torch.cat([y[:, :3], goal.repeat_interleave(2, 0), torch.zeros_like(y[:, 6:])], 1)
    return (
        torch.where(accept[:, None, None, None], bg, x),
        torch.where(accept[:, None], labels, y),
        visible.float().mean(),
    )


def train(seed, steps):
    torch.manual_seed(seed + 988)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.09)
    torch.backends.cudnn.allow_tf32 = True
    root = OUT / "cube"
    folder = root / f"independent_{seed}"
    folder.mkdir(exist_ok=True)
    panels, ids = register("cube")
    checkpoint = root / f"joint_{seed}/model_5000.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["meta"]["split"] == file_digest(root / "panels.json") and state["meta"]["seed"] == seed
    cache = Path(state["meta"]["cache"])
    assert read(cache / "progress.json")["split"] == panels["base"]
    rgb = np.load(cache / "rgb.npy", mmap_mode="r")
    u = np.load(cache / "actions.npy", mmap_mode="r")[ids]
    y, physics = charts(u)
    library = torch.from_numpy(np.ascontiguousarray(rgb[ids, 0])).cuda()
    static = torch.from_numpy(
        np.median(rgb[ids[:300], ::13].reshape(-1, 112, 112, 3)[::9], axis=0).astype(np.uint8)
    ).cuda()
    centers = torch.from_numpy(np.ascontiguousarray(y[:, 0, 3:6])).cuda()
    auxiliary = np.random.default_rng(611 + seed)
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
        shared=file_digest(Path(__file__).with_name("omni_v12_pfi_tether.py")),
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
        m = int(0.43 * n)
        ref = torch.from_numpy(auxiliary.integers(0, len(library), size=m)).cuda()
        obs[: 2 * m], targets[: 2 * m], fraction = detach_block(
            obs[: 2 * m], targets[: 2 * m], library[ref], centers[ref], static
        )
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
        loss = motion + 0.55 * relative + 0.28 * after + 0.3 * close + 0.45 * pred + 0.3 * inv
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
                torch.stack([loss, motion, relative, close, after, pred, inv, fraction])
                .detach()
                .cpu()
                .tolist(),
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
