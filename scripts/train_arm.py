import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.multi.arm import ArmSight
from fiber.multi.vision import project


def dataset(val, device, view="rgb"):
    frames = []
    targets = []
    for count in (2, 3):
        folder = Path("data/multi") / (f"{view}{count}" + ("_val" if val else ""))
        images = np.load(folder / "rgb.npy", mmap_mode="c")
        with np.load(folder / "obs.npz") as f:
            arms = f["obs"][:, :19]
        frames.append(torch.as_tensor(images, device=device))
        targets.append(arms)
    x = np.concatenate(targets)
    uv = project(x[:, 12:15] * 0.1 + np.array([0.425, 0, 0])).astype(np.float32)
    return torch.cat(frames), torch.as_tensor(x, device=device), torch.as_tensor(uv, device=device)


def train(seed=0, steps=12500, bs=192, device="cuda", lr=0.0012, save=None):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    t = time.monotonic()
    model = ArmSight().to(device, memory_format=torch.channels_last)
    tr = dataset(False, device)
    va = dataset(True, device)
    model.mean.copy_(tr[1].mean(0))
    model.sd.copy_(tr[1].std(0).clamp_min(0.05))
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(
        "data",
        tr[0].shape,
        time.monotonic() - t,
        "params",
        sum(v.numel() for v in model.parameters()),
        flush=True,
    )
    save = Path(save or f"models/arm_{seed}.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.08, cycle_momentum=False, final_div_factor=25.0
    )
    ea, ma = (
        [v for v in obj.state_dict().values() if v.dtype == torch.float32] for obj in (ema, model)
    )
    log = []
    for i in range(steps):
        idx = torch.randint(len(tr[0]), (bs,), device=device)
        x, a, w = (v[idx] for v in tr)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss, stats = model.loss(x, a, w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(ea, ma, max(0.018, 1 / (i + 1)))
            if i % 500 == 0 or i == steps - 1:
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"
                ):
                    mm = torch.cat([ema(x)[0] for x in va[0].split(bs)])
                    arm = va[1]
                    e = mm - arm
                    xyz = e[:, 12:15].abs().mean(0) * 100
                    angle = (mm[:, 15:17] * arm[:, 15:17]).sum(-1).abs().clamp(max=1).acos()
                    val = [
                        *xyz.tolist(),
                        angle.mean().item(),
                        e[:, 17].abs().mean().item(),
                        e[:, 18].abs().mean().item(),
                    ]
                log.append(
                    dict(step=i, train=stats.tolist(), dev=val, seconds=time.monotonic() - t)
                )
                print(
                    i,
                    "train",
                    round(loss.item(), 3),
                    "dev",
                    np.round(val, 4),
                    round(log[-1]["seconds"], 1),
                    flush=True,
                )
                if i % 2000 == 0 or i == steps - 1:
                    torch.save(
                        dict(
                            model=ema.state_dict(),
                            config=model.cfg,
                            seed=seed,
                            step=i,
                            steps=steps,
                            bs=bs,
                            lr=lr,
                            log=log,
                        ),
                        save.with_suffix(".tmp"),
                    )
                    save.with_suffix(".tmp").replace(save)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=12500)
    p.add_argument("--bs", type=int, default=192)
    p.add_argument("--lr", type=float, default=0.0012)
    p.add_argument("--save")
    train(**vars(p.parse_args()))
