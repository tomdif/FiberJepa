"""Supervise the visual side of the object chart on public offline play data."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.multi.vision import PoseChart


def data(validation, device, counts):
    pack = []
    for count in counts:
        path = Path("data/multi") / (f"rgb{count}" + ("_val" if validation else ""))
        with np.load(path / "crop.npz") as f:
            pack.append(
                tuple(f[k].reshape(-1, *f[k].shape[2:]) for k in ["crops", "uv", "xy4", "sup"])
            )
    return [torch.as_tensor(np.concatenate(v), device=device) for v in zip(*pack)]


def train(seed=0, steps=8000, bs=512, lr=0.0018, device="cuda", save=None, counts=(2, 3)):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    t = time.monotonic()
    model = PoseChart().to(device)
    model.model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    tr, dev = data(False, device, counts), data(True, device, counts)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.07, cycle_momentum=False)
    log = []
    path = Path(save or f"models/pose_{seed}.pt")
    ea, ma = (
        [p for p in net.state_dict().values() if p.dtype == torch.float32] for net in (ema, model)
    )
    for i in range(steps):
        ids = torch.randint(len(tr[0]), (bs,), device=device)
        a, x, y, h = (v[ids] for v in tr)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss, stats = model.loss(a, x, y, h)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(ea, ma, max(1 / (1 + i), 0.02))
            if i % 500 == 0 or i == steps - 1:
                c, v, g, l = dev
                pred = torch.cat([ema(c[j : j + bs], v[j : j + bs]) for j in range(0, len(c), bs)])
                reg = (pred[:, :2] - g[:, :2]).abs().mean(1)
                angle = (
                    torch.atan2(
                        g[:, 2] * pred[:, 3] - g[:, 3] * pred[:, 2],
                        (g[:, 2:4] * pred[:, 2:4]).sum(1),
                    ).abs()
                    / 4
                )
                layer = pred[:, 5:].argmax(1)
                good = l < 3
                val = [
                    reg[good].mean().item(),
                    angle[good].mean().item(),
                    (l == layer).float().mean().item(),
                ]
                log.append(
                    dict(step=i, train=stats.tolist(), dev=val, seconds=time.monotonic() - t)
                )
                print(
                    i,
                    np.round(stats.tolist(), 4),
                    np.round(val, 4),
                    round(log[-1]["seconds"], 2),
                    flush=True,
                )
                torch.save(
                    dict(
                        config=model.cfg,
                        model=ema.state_dict(),
                        steps=steps,
                        step=i,
                        seed=seed,
                        bs=bs,
                        lr=lr,
                        log=log,
                        counts=counts,
                    ),
                    path.with_suffix(".tmp"),
                )
                path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--device", default="cuda")
    p.add_argument("--counts", nargs="+", type=int, default=[2, 3])
    p.add_argument("--save")
    train(**vars(p.parse_args()))
