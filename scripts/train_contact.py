"""Training the image-based contact verifier on strictly held-out episode splits."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.contact import Contact, training_data
from fiber.push import frame_loss


def train(
    seed=0,
    steps=16000,
    bs=1024,
    device="cuda",
    lr=0.002,
    save=None,
    graph=True,
    match=True,
    width=192,
):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    t = time.monotonic()
    z, a, k, all_rows, near, hard, dev = training_data(device)
    a = a.float()
    z = z.float()
    save = Path(save or f"models/contact_{seed}.pt")
    if not match and save.name == f"contact_{seed}.pt":
        raise ValueError("choose a distinct control file name")
    model = Contact(width).to(device)
    model.kernel.copy_(k)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    avg, live = list(ema.parameters()), list(model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.005, fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.075, cycle_momentum=False
    )
    print(
        "training",
        seed,
        steps,
        "plan",
        len(all_rows),
        len(near),
        len(hard),
        len(dev),
        "params",
        sum(v.numel() for v in live),
        "k",
        k.cpu().numpy().round(4),
        flush=True,
    )
    assert len(hard) > 0 and len(near) > 0

    def get(rows, steps):
        i = rows[:, None] + torch.arange(-2, steps + 1, device=device)
        return z[i[:, 2:]], a[i[:, :2]], a[i[:, 2:-1]]

    def sample(n):
        def rd(x, j):
            return x[torch.randint(len(x), (j,), device=device)]

        ids = torch.cat([rd(all_rows, bs // 4), rd(near, bs // 4), rd(hard, bs - 2 * (bs // 4))])
        return get(ids, n)

    val = get(dev[torch.randperm(len(dev), device=device)[:3072]], 25)

    def gradient(n):
        opt.zero_grad(set_to_none=True)
        objective, vector = model.loss(*sample(n), match=match)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(live, 1.0)
        return vector

    log = []
    means = torch.zeros(6, device=device)
    batch = 0
    last = -1
    for i in range(steps):
        n = 1 if i < steps * 0.2 else 3 if i < steps * 0.43 else 6 if i < steps * 0.68 else 10
        if last != n:
            cap = None
            last = n
            begin = i
        if device == "cuda" and graph and i - begin == 5:
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                vec = gradient(n)
        if cap is not None:
            cap.replay()
        else:
            vec = gradient(n)
        opt.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, live, max(1.0 / (1 + i), 0.016))
            means += vec
            batch += 1
            if i % 400 == 0 or i == steps - 1:
                y, h, x = val
                forecast, _ = ema.rollout(y[:, 0], h, x, True)
                pos, ang = frame_loss(forecast, y[:, 1:])
                measure = (pos + 650 * ang).sqrt()
                loss = measure.mean(0)[[0, 4, 9, 24]].cpu().numpy()
                rmse = pos.mean(0).sqrt()[[0, 4, 9, 24]].cpu().numpy()
                record = dict(
                    step=i,
                    n=n,
                    seconds=time.monotonic() - t,
                    train=(means / batch).cpu().tolist(),
                    dev=loss.tolist(),
                    rmse=rmse.tolist(),
                )
                print(
                    i,
                    n,
                    round(record["seconds"], 2),
                    "train",
                    np.round(record["train"], 4),
                    "dev",
                    loss.round(3),
                    "pos",
                    rmse.round(3),
                    flush=True,
                )
                if not np.isfinite(record["train"]).all() or not np.isfinite(loss).all():
                    raise ValueError("diverged")
                log.append(record)
                means.zero_()
                batch = 0
                if i % 1600 == 0 or i == steps - 1:
                    torch.save(
                        dict(
                            model=ema.state_dict(),
                            config=model.cfg,
                            log=log,
                            steps=steps,
                            step=i,
                            seed=seed,
                            bs=bs,
                            lr=lr,
                            match=match,
                            graph=graph,
                        ),
                        save.with_suffix(".tmp"),
                    )
                    save.with_suffix(".tmp").replace(save)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--save")
    p.add_argument("--device", default="cuda")
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--no-graph", dest="graph", action="store_false")
    p.add_argument("--no-match", dest="match", action="store_false")
    train(**vars(p.parse_args()))
