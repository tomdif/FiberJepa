"""Fit a conditional distribution of visual pusher positions on training episodes."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.missing import Hidden, dataset


def train(seed=0, steps=12000, bs=1024, device="cuda", lr=0.002):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    save = Path(f"models/hidden_{seed}.pt")
    t = time.monotonic()
    z, a, rows, val = dataset(device)
    net = Hidden().to(device)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    params = list(net.parameters())
    avg = list(ema.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.005, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, steps, pct_start=0.08, cycle_momentum=False)
    print("rows", len(rows), "dev", len(val), "params", sum(p.numel() for p in params), flush=True)
    inds = torch.arange(-5, 0, device=device)

    def batch(ix):
        return z[ix], z[ix + 25], a[ix[:, None] + inds]

    val = batch(val[torch.randperm(len(val), device=device)[:4096]])

    def gradient():
        opt.zero_grad(set_to_none=True)
        ids = rows[torch.randint(len(rows), (bs,), device=device)]
        inputs = batch(ids)
        start = torch.rand(bs, 1, device=device) < 0.45
        value = net.objective(*inputs, start, True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        return value.detach()

    log = []
    mean = z.new_zeros(())
    cap = None
    ns = 0
    for i in range(steps):
        if device == "cuda" and i == 10:
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                err = gradient()
        if cap is None:
            err = gradient()
        else:
            cap.replay()
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, max(1.0 / (i + 1), 0.01))
            mean += err
            ns += 1
            if i % 500 == 0 or i == steps - 1:
                measure = [
                    float(
                        ema.objective(*val, torch.full((len(val[0]), 1), s, device=device), False)
                    )
                    for s in (False, True)
                ]
                rec = dict(
                    step=i, dev=measure, train=float(mean / ns), seconds=time.monotonic() - t
                )
                assert np.isfinite(measure).all() and np.isfinite(rec["train"])
                print(
                    i,
                    np.round(measure, 4),
                    round(rec["train"], 4),
                    round(rec["seconds"], 1),
                    flush=True,
                )
                log.append(rec)
                ns = 0
                mean.zero_()
                if i % 2000 == 0 or i == steps - 1:
                    torch.save(
                        dict(
                            model=ema.state_dict(),
                            config=ema.cfg,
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
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", default=12000, type=int)
    p.add_argument("--bs", default=1024, type=int)
    train(**vars(p.parse_args()))
