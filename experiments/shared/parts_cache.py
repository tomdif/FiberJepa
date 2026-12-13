"""Cache unlabeled image measurements only on windows eligible for training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.shared.color import N
from fiber.shared.parts import FEATURES, Parts

from .data import SIDE, TASKS, check, digest, signature
from .pairs import save
from .palette import PATH

FOLDER = Path("scratch/parts")


def measure(net, frames, device, batch=128):
    y = np.empty((len(frames), N, FEATURES), np.float32)
    for i in range(0, len(y), batch):
        u = torch.as_tensor(frames[i : i + batch], device=device)
        v = net(u)
        y[i : i + len(v)] = v.cpu().numpy()
    check(np.isfinite(y).all(), "Measurements")
    return y


def collect(tasks, device, dest):
    from .data import select
    from .partition import training

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    net = Parts(json.loads(PATH.read_bytes())["centers"]).eval().to(device)
    root = Path("data")
    dest.mkdir(exist_ok=True, parents=True)
    for task in tasks:
        file = dest / (task + ".npz")
        check(not file.exists(), "Existing cache")
        rows, a, index, info = select(task, subset=training)
        x = np.load(
            root / f"{task}.rgb{SIDE}_{info['prefix']}.npy", mmap_mode="r", allow_pickle=False
        )
        y = np.empty((len(rows), N, FEATURES), np.float32)
        for lo in range(0, len(rows), 8192):
            take = rows[lo : lo + 8192]
            y[lo : lo + len(take)] = measure(net, x[take], device)
            if lo % 131072 == 0:
                print(task, lo, len(rows), flush=True)
        sha = np.frombuffer(bytes.fromhex(digest("fiber/shared/parts.py")), dtype=np.uint8)
        save(file, dict(y=y, actions=a, rows=rows, valid=index, source=sha))
        print(task, "complete", len(y), signature(y), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    cli.add_argument("--dest", type=Path, default=FOLDER)
    collect(**vars(cli.parse_args()))
