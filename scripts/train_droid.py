"""Train on DROID robot demonstrations. Only RGB and 5 Hz incremental actions enter the loss."""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from fiber.droid import RobotFiber

ROOT = Path("data/clips")


def files(split, count=None):
    base = ROOT / split
    groups = {"train": (24, 586), "dev": (0, 12), "confirm": (12, 24)}
    lo, hi = groups[split]
    if count is not None:
        hi = min(hi, count + lo)
    output = []
    for k in range(lo, hi):
        p = base / f"s{k:04d}.json"
        d = json.loads(p.read_text())
        assert d["split"] == split and d["version"] == "v1" and 1 <= d["n"] <= 768
        output.append(p)
    return output


def sample(file, rng):
    data = np.load(file.with_suffix(".npy"), mmap_mode="r")
    with np.load(file.with_suffix(".npz")) as arr:
        actions = arr["actions"]
    assert len(actions) == len(data)
    phase = rng.integers(1, 6, size=len(data))
    ids = np.stack([np.zeros_like(phase), phase, np.full_like(phase, 6)], 1)
    frames = data[np.arange(len(phase))[:, None], ids]
    return frames, actions, phase


class Windows(IterableDataset):
    def __init__(self, paths, bs, seed, group=4):
        super().__init__()
        self.paths, self.bs, self.seed, self.group = paths, bs, seed, group

    def __iter__(self):
        worker = get_worker_info()
        wid = worker.id if worker else 0
        n = worker.num_workers if worker else 1
        order = np.random.default_rng([self.seed, 46556])
        rng = np.random.default_rng([self.seed, 43666, wid])
        extra = None
        while True:
            sequence = order.permutation(len(self.paths))[wid::n]
            for i in range(0, len(sequence), self.group):
                parts = [sample(self.paths[int(k)], rng) for k in sequence[i : i + self.group]]
                if extra is not None:
                    parts.append(extra)
                arrays = tuple(np.concatenate(x, axis=0) for x in zip(*parts))
                del parts
                shuf = rng.permutation(len(arrays[0]))
                last = len(shuf) // self.bs * self.bs
                extra = tuple(a[shuf[last:]] for a in arrays)
                for j in range(0, last, self.bs):
                    ids = shuf[j : j + self.bs]
                    yield tuple(torch.from_numpy(a[ids]) for a in arrays)
                del arrays


def train(
    seed=1,
    steps=25000,
    bs=160,
    lr=0.0016,
    device="cuda",
    workers=3,
    variant="full",
    save=None,
    shards=None,
    amp=True,
    group=3,
    log_interval=250,
):
    t = time.monotonic()
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = RobotFiber().to(device)
    model.encoder.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    def tensorlist(m):
        return [p for p in m.state_dict().values() if p.dtype == torch.float32]

    avg, params = tensorlist(ema), tensorlist(model)
    save = Path(save or f"models/droid_{variant}_{seed}.pt")
    save.parent.mkdir(exist_ok=True, parents=True)
    paths = files("train", shards)
    if len(paths) < max(1, workers):
        raise ValueError("need a shard per worker")
    manifest = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    info = dict(
        episodes=sum(len(json.loads(p.read_text())["episodes"]) for p in paths),
        rows=sum(json.loads(p.read_text())["n"] for p in paths),
        shards=len(paths),
        sha256=manifest,
        workers=workers,
        group=group,
    )
    print(
        "training",
        seed,
        variant,
        steps,
        bs,
        info,
        "parameters",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    loader = iter(
        DataLoader(
            Windows(paths, bs, seed, group),
            batch_size=None,
            num_workers=workers,
            pin_memory=device == "cuda",
        )
    )
    valid = []
    rng = np.random.default_rng(8528)
    for p in files("dev", 3):
        data = sample(p, rng)
        ids = rng.permutation(len(data[0]))[:bs]
        valid.append(tuple(torch.as_tensor(v[ids], device=device) for v in data))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, fused=device == "cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, lr, steps, pct_start=0.08, cycle_momentum=False, final_div_factor=25.0
    )

    def context():
        return torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda" and amp
        )

    accum = torch.zeros(8, device=device)
    m = 0
    log = []
    for i in range(steps):
        x = [a.to(device, non_blocking=True) for a in next(loader)]
        opt.zero_grad(set_to_none=True)
        with context():
            loss, vector = model.loss(*x, variant=variant)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, max(0.012, 1 / (i + 1)))
            accum += vector
            m += 1
        if i % log_interval == 0 or i == steps - 1:
            with torch.no_grad(), context():
                val = (
                    torch.stack([ema.loss(*b, aug=False, variant=variant)[1] for b in valid])
                    .mean(0)
                    .cpu()
                    .numpy()
                )
            train = (accum / m).cpu().numpy()
            accum.zero_()
            m = 0
            dt = time.monotonic() - t
            print(i, "time", round(dt, 1), "train", train.round(4), "dev", val.round(4), flush=True)
            if not (np.isfinite(val).all() and np.isfinite(train).all()):
                raise ValueError("diverged")
            log.append(dict(step=i, train=train.tolist(), dev=val.tolist(), seconds=dt))
            if i % (4 * log_interval) == 0 or i == steps - 1:
                torch.save(
                    dict(
                        model=ema.state_dict(),
                        config=model.cfg,
                        log=log,
                        seed=seed,
                        step=i,
                        steps=steps,
                        variant=variant,
                        lr=lr,
                        bs=bs,
                        info=info,
                    ),
                    save.with_suffix(".part"),
                )
                save.with_suffix(".part").replace(save)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=25000)
    p.add_argument("--bs", type=int, default=160)
    p.add_argument("--lr", type=float, default=0.0016)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--group", type=int, default=3)
    p.add_argument("--shards", type=int)
    p.add_argument("--log-interval", type=int, default=250)
    p.add_argument("--variant", default="full", choices=["full", "aligned"])
    p.add_argument("--save")
    p.add_argument("--no-amp", action="store_false", dest="amp")
    train(**vars(p.parse_args()))
