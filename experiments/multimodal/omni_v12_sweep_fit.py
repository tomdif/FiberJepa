"""Predict the unmodified embedding on nine-source replay under unknown lighting."""

import hashlib
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_light_field as anch
from . import omni_v12_sweep_model as model
from . import omni_v12_way_eval as old
from .omni_v12_cache import file_digest, save_json
from .omni_v12_way_fit import FITS, data

OUT = old.OUT.parent / "sweep_fit"
WEIGHTS = Path("scratch/v12_sweep_fit")
SEED = 101331021
PER = 1152
STEPS = 2200


def distort(image, index):
    rng = np.random.default_rng(SEED + index + 1)
    theta = rng.uniform(-np.pi, np.pi)
    y, x = np.mgrid[-1:1:112j, -1:1:112j]
    t = np.cos(theta) * x + np.sin(theta) * y
    band = (np.tanh((t + rng.uniform(-0.45, 0.45)) * rng.uniform(1.8, 5.0)) + 1) / 2
    light = rng.uniform(0.32, 0.66) + (band[..., None] if index % 3 else 0.0) * rng.uniform(0.26, 0.79)
    gamma = rng.uniform(0.77, 1.20)
    values = (image.astype(np.float32) / 255) ** gamma * 255 * light * rng.uniform(
        0.76, 1.18, 3
    ) + rng.uniform(-4.0, 8.0, 3)
    return np.rint(values).clip(0, 255).astype(np.uint8)


@torch.no_grad()
def dataset():
    (x, _, _), sizes, index = data.replay()
    rng = np.random.default_rng(SEED)
    pairs = []
    start = 0
    for n in sizes:
        idx = start + np.concatenate([rng.permutation(n) for _ in range(3)])[:PER]
        j = rng.integers(5, size=PER)
        pairs.extend(np.stack([idx, j, j + 6], 1).tolist())
        start += n
    ix, a, b = torch.tensor(pairs, device=x.device).T
    clean = x[ix, a].contiguous()
    ref = x[ix, b].cpu().numpy()
    del x
    raw = np.stack([distort(row, j) for j, row in enumerate(clean.cpu().numpy())])
    active = []
    restored = []
    for i, (u, v) in enumerate(zip(raw, ref, strict=True)):
        f, result = anch.anchor(u, v)
        active.append(result["used"])
        restored.append(f)
        if i % PER == PER - 1:
            print("anchored", i + 1, sum(active), flush=True)
    fixed = np.stack(restored)
    keep = np.array(active)
    assert np.array_equal(fixed[~keep], raw[~keep])
    config = dict(
        groups=sizes,
        inputs=index,
        rows=pairs,
        raw=old.f.sha(raw),
        fixed=old.f.sha(fixed),
        active=keep.reshape(9, PER).sum(1).tolist(),
        mask=old.f.sha(keep),
    )
    return (
        clean,
        torch.from_numpy(raw).cuda(),
        torch.from_numpy(fixed).cuda(),
        torch.from_numpy(keep).cuda(),
        config,
    )


@torch.no_grad()
def latents(fit, clean, raw, fixed):
    net, sha, _ = old.load_net(fit)
    teacher = net.encoder.cuda().eval().requires_grad_(False)
    a = []
    y = []
    for j in range(0, len(clean), 48):
        sl = slice(j, j + 48)
        a.append(model.encode(teacher, raw[sl], fixed[sl]))
        y.append(teacher(clean[sl]))
    return torch.cat(a), torch.cat(y), sha


def train(fit, mode, z, target, active, key, cfg):
    dst = OUT / str(fit) / mode
    dst.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    p = dst / "plan.json"
    path = WEIGHTS / f"{mode}_{fit}.pt"
    assert not p.exists() and not path.exists()
    seed = SEED + fit
    torch.manual_seed(seed)
    net = model.Restore().cuda().train()
    save_json(
        p,
        dict(
            code=file_digest(Path(__file__)),
            modules={
                k: file_digest(Path(__file__).with_name("omni_v12_" + k + ".py"))
                for k in [
                    "way_eval",
                    "way_fit",
                    "way_guide",
                    "branch_fit",
                    "control",
                    "coherence",
                    "sweep_model",
                    "light_field",
                    "light_anchor",
                ]
            },
            fit=fit,
            mode=mode,
            parent=key,
            source=data.PARENT,
            seed=seed,
            steps=STEPS,
            batch=144,
            params=sum(p.numel() for p in net.parameters()),
            data=cfg,
            protocol="One image encoder and one controller per fit for all nine sources. Synthetic exposure applied to the present observation only. Gated on support from the field estimator. Predict the frozen teacher embedding of the original observation. Paired uses raw and corrected exposure. Sweep adds four synthetic lighting directions to the same corrected exposure. The goal is used for calibration only, never as a latent input to the predictor. Same extra parameters, training rows and updates in both. Compare against raw, field and the clean ceiling on new camera views and unseen shifts.",
        ),
    )
    lock = file_digest(p)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, fused=True, weight_decay=0.03)
    tic = time.monotonic()
    idx = []
    stats = 0.0
    curves = []
    for i in range(1, STEPS + 1):
        sample = (
            torch.arange(9, device=z.device)[:, None] * PER + torch.randint(PER, (9, 16), device=z.device)
        ).flatten()
        idx.append(sample.int())
        code = z[sample]
        keep = active[sample]
        optimizer.param_groups[0]["lr"] = (
            0.00055 * min(1.0, i / 110) * (0.05 + 0.95 * math.cos(math.pi * 0.5 * i / STEPS) ** 2)
        )
        optimizer.zero_grad(set_to_none=True)
        pred = net(code, keep, mode)
        error = (pred - target[sample]).square().mean(-1)
        orig = (code[:, 1] - target[sample]).square().mean(-1)
        mask = keep.float()
        loss = (error * mask).sum() / mask.sum().clamp_min(1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.7)
        optimizer.step()
        stats = stats + torch.stack(
            [loss.detach(), (orig * mask).sum() / mask.sum().clamp_min(1.0), mask.mean()]
        )
        if i % 200 == 0:
            vals = (stats / 200).tolist()
            assert np.isfinite(vals).all()
            curves.append([i, *vals, time.monotonic() - tic])
            stats = 0.0
            print(fit, mode, i, np.round(vals, 5), flush=True)
    old.core.atomic_save(path, dict(plan=lock, state=net.cpu().state_dict()))
    save_json(
        dst / "score.json",
        dict(
            plan=lock,
            sha=file_digest(path),
            curves=curves,
            draw=hashlib.sha256(torch.stack(idx).cpu().numpy().tobytes()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.19)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    clean, raw, fixed, active, cfg = dataset()
    for fit in FITS:
        z, target, key = latents(fit, clean, raw, fixed)
        for mode in model.MODES:
            train(fit, mode, z, target, active, key, cfg)
