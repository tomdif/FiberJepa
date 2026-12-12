"""Fit contact-frame prediction on disjoint RGB play episodes."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from fiber.contour.model import FrameJEPA
from scripts.train_pro import transitions


def fit(
    seed=0,
    steps=20000,
    size=1536,
    lr=0.0018,
    device="cuda",
    width=160,
    name="frame",
    match=True,
    mixed="",
    legacy_kernel=False,
):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    file = Path(f"models/{name}_{seed}.pt")
    if file.exists():
        raise FileExistsError(file)
    tic = time.monotonic()
    if mixed:
        from .play import pool

        obs, action, rows, move, hard, val, digest = pool(device, mixed)
    else:
        obs, action, rows, move, hard, val, digest = transitions(device)
    model = FrameJEPA(width=width).to(device)
    if mixed and not legacy_kernel:
        from .play import calibrate

        model.initialize_kernel(calibrate(obs, action))
    else:
        model.initialize_kernel(np.load("data/pro/kernel.npy"))
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    avg, params = list(teacher.parameters()), list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.008, fused=device == "cuda")
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.065, cycle_momentum=False
    )
    print(
        "training",
        name,
        "seed",
        seed,
        "steps",
        steps,
        "transitions",
        len(rows),
        len(move),
        len(hard),
        "holdout",
        len(val),
        "parameters",
        sum(p.numel() for p in params),
        digest,
        flush=True,
    )

    def window(ids, h):
        idx = ids[:, None] + torch.arange(h + 1, device=device)
        return obs[idx], action[idx[:, :-1]]

    valid, acts = window(val[torch.randperm(len(val), device=device)[:4096]], 20)

    def gradient(h):
        opt.zero_grad(set_to_none=True)

        def pick(ids, n):
            return ids[torch.randint(len(ids), (n,), device=device)]

        ids = torch.cat(
            [pick(rows, size // 3), pick(move, size // 3), pick(hard, size - 2 * (size // 3))]
        )
        loss, metrics = model.objective(*window(ids, h), match=match)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        return metrics

    log = []
    sums = torch.zeros(6, device=device)
    batch = last = 0
    for i in range(steps):
        h = (1, 2, 4, 6)[4 * i // steps]
        if h != last:
            last, begin, cap = h, i, None
        if device == "cuda" and i == begin + 5:
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                metrics = gradient(h)
        if cap is not None:
            cap.replay()
        else:
            metrics = gradient(h)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, max(0.016, 1.0 / (1 + i)))
            sums += metrics
            batch += 1
            if i % 500 == 0 or i == steps - 1:
                y = teacher.rollout(valid[:, 0], acts)[..., :6] - valid[:, 1:, :6]

                def metric(e):
                    return e.norm(dim=-1).mean(0)[[0, 3, 9, 19]].cpu().numpy()

                arm, obj, angle = (
                    metric(y[..., :2]),
                    metric(y[..., 2:4]),
                    metric(y[..., 4:]) * 57.296,
                )
                rec = dict(
                    step=i,
                    h=h,
                    seconds=time.monotonic() - tic,
                    train=(sums / batch).cpu().tolist(),
                    pusher=arm.tolist(),
                    block=obj.tolist(),
                    angle=angle.tolist(),
                )
                log.append(rec)
                print(
                    i,
                    h,
                    round(rec["seconds"], 2),
                    "train",
                    np.round(rec["train"], 4),
                    "dev px",
                    arm.round(2),
                    obj.round(2),
                    "deg",
                    angle.round(2),
                    flush=True,
                )
                if not np.isfinite(rec["train"]).all() or not np.isfinite(arm + obj + angle).all():
                    raise ValueError("Nonfinite loss or prediction")
                sums.zero_()
                batch = 0
                if i % 2500 == 0 or i == steps - 1:
                    tmp = file.with_suffix(".tmp")
                    torch.save(
                        dict(
                            model=teacher.state_dict(),
                            config=model.cfg,
                            log=log,
                            steps=steps,
                            step=i,
                            seed=seed,
                            size=size,
                            lr=lr,
                            match=match,
                            mixed=mixed,
                            data=digest,
                        ),
                        tmp,
                    )
                    tmp.replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=1536)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lr", type=float, default=0.0018)
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--name", default="frame")
    p.add_argument("--no-match", dest="match", action="store_false")
    p.add_argument("--mixed", default="")
    p.add_argument("--legacy-kernel", action="store_true", help="Only for the swept pilot")
    fit(**vars(p.parse_args()))
