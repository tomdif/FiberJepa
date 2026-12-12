"""Train one pixel-only NeuralFiber model from RGB + normalized action logs."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.data import DEFAULT_PREFIX, Archive
from fiber.neural import NeuralFiber


def train(
    task="cube",
    seed=0,
    steps=15000,
    bs=128,
    device="cuda",
    save=None,
    lr=0.0015,
    limit=None,
    amp=True,
    history_drop=0.25,
    variant="full",
):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    limit = limit or DEFAULT_PREFIX[task]
    prefix = "neural" if variant == "full" else variant
    save = Path(save or f"models/{prefix}_{task}_{seed}.pt")
    save.parent.mkdir(exist_ok=True, parents=True)
    with Archive(task, prefix=limit) as db:
        e = db.episodes
        rows = e.windows(25, history=5)
        val = e.windows(25, history=5, split="val")
        prim = e.windows(1)
        a = db.act[:limit]
        na = a.shape[1]
        mu = np.mean(a[prim].astype(float), 0)
        sd = np.std(a[prim].astype(float), 0)
    cfg = dict(na=na, nc=3 if task == "cube" else 2, nz=128, width=384, block=5, unit=5.0)
    model = NeuralFiber(**cfg)
    model.scale.copy_(torch.as_tensor(sd, dtype=torch.float32))
    model.action_bias.copy_(torch.as_tensor(mu, dtype=torch.float32))
    model.to(device)
    model.obs.tower.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(
        "training",
        task,
        seed,
        "windows",
        len(rows),
        len(val),
        "parameters",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.06, cycle_momentum=False, final_div_factor=25.0
    )
    rgb = np.load(f"data/{task}.rgb112_{limit}.npy", mmap_mode="c")
    cache = torch.as_tensor(rgb, device=device)
    act = torch.as_tensor(a, device=device)
    rows = torch.as_tensor(rows, device=device)
    val = torch.as_tensor(val, device=device)
    sh = torch.arange(-5, 25, device=device)
    fs = torch.arange(0, 26, 5, device=device)

    def sample(r, aug):
        idx = r[torch.randint(len(r), (bs,), device=device)]
        x = cache[idx[:, None] + fs]
        u = act[idx[:, None] + sh]
        h = u[:, :5]
        if aug and history_drop > 0:
            h = h * (torch.rand(bs, 1, 1, device=device) > history_drop)
        return x, u[:, 5:].reshape(bs, 5, 5, na), h

    log = []
    t = time.monotonic()
    mean = torch.zeros(8, device=device)
    n = 0
    names = ["objective", "anchor", "track", "pred", "inv", "short", "reg", "closed"]
    ema_v = [p for p in ema.state_dict().values() if p.dtype == torch.float32]
    model_v = [p for p in model.state_dict().values() if p.dtype == torch.float32]
    for i in range(steps):
        joint = 0.2 if i > steps * 0.15 else 0.0
        x = sample(rows, True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda" and amp
        ):
            loss, v = model.loss(*x, joint=joint, variant=variant)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_v, model_v, max(0.015, 1 / (i + 1)))
            mean += v
            n += 1
        if i % 250 == 0 or i == steps - 1:
            with (
                torch.no_grad(),
                torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda" and amp
                ),
            ):
                vals = []
                for _ in range(4):
                    loss2, v = ema.loss(*sample(val, False), joint=0.2, variant=variant)
                    vals.append(v)
                vm = torch.stack(vals).mean(0).cpu().numpy()
            train = (mean / n).cpu().numpy()
            mean.zero_()
            n = 0
            record = dict(
                step=i,
                train=dict(zip(names, train.tolist())),
                val=dict(zip(names, vm.tolist())),
                seconds=time.monotonic() - t,
            )
            print(
                i,
                "train",
                train.round(4),
                "val",
                vm.round(4),
                "secs",
                round(record["seconds"], 1),
                flush=True,
            )
            if not np.isfinite(vm).all():
                raise ValueError("nonfinite")
            log.append(record)
            if i % 1000 == 0 or i == steps - 1:
                torch.save(
                    dict(
                        model=ema.state_dict(),
                        config=cfg,
                        log=log,
                        seed=seed,
                        step=i,
                        steps=steps,
                        task=task,
                        variant=variant,
                        history_drop=history_drop,
                        limit=limit,
                        lr=lr,
                        bs=bs,
                    ),
                    save.with_suffix(".part"),
                )
                save.with_suffix(".part").replace(save)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--task", default="cube")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--steps", type=int, default=15000)
    a.add_argument("--bs", type=int, default=128)
    a.add_argument("--device", default="cuda")
    a.add_argument("--variant", choices=["full", "aligned", "inverse"], default="full")
    a.add_argument("--save")
    a.add_argument("--lr", type=float, default=0.0015)
    a.add_argument("--limit", type=int)
    a.add_argument("--no-amp", action="store_false", dest="amp")
    a.add_argument("--history-drop", type=float, default=0.25)
    train(**vars(a.parse_args()))
