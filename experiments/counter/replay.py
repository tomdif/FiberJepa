"""Make alternative-path predictions and preserve exactly what was scored."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.slip.probe import residual
from experiments.transfer.records import read, require, sha, write

from .cache import DEST, SPLITS, TIMES, K, R
from .data import load
from .fit import FITS, OUT, restore
from .model import ARMS, CODE, access, transfer

BASELINES = ("stay", "observed", "cold", "translate", "memory", "carry")
ROOT = Path("results/slip/counter")


def baseline(arm, x, d, row, i, j):
    if arm == "stay":
        return x["start"][..., :6]
    if arm == "observed":
        return x["measured"]
    if arm in ("cold", "translate"):
        proposed = d["rollout"][row, R, j]
        seen = d["rollout"][row, R, i]
    else:
        require(arm in ("memory", "carry"), "Unknown baseline")
        proposed = x["option"]
        seen = x["seen"]
    if arm in ("cold", "memory"):
        return proposed
    return transfer(seen, x["measured"], proposed, x["start"][..., 4:6])


def indices(d, batch):
    row, i, j = d["valid"].nonzero(as_tuple=True)
    for k in range(0, len(row), batch):
        yield row[k : k + batch], i[k : k + batch], j[k : k + batch]


@torch.no_grad()
def replay(d, arm, net=None, batch=32768, echo=False):
    """Query only the forward inputs. Accumulate all alternatives in order."""
    loc, z, gates = [], [], []
    for row, i, j in indices(d, batch):
        x = access(d, row, i, j)
        if net is None:
            y = baseline(arm, x, d, row, i, j)
        else:
            y, code, _, weight = net(x, ARMS[arm][0])
            # Read targets only after the forward pass.
            truth = d["encoded"][row, j, :CODE].float()
            z.append((code - truth).square().mean(-1))
            gates.append(weight)
        loc.append(y[:, 2:6])
    result = {"forecast": torch.cat(loc)}
    if z:
        result.update(mse=torch.cat(z), gate=torch.cat(gates).half())
    require(all(t.isfinite().all() for t in result.values()), "Forecast not finite")
    if echo:
        row, i, j = d["valid"].nonzero(as_tuple=True)
        truth = d["observed"][row, j]
        pred = torch.cat([truth[:, :2], result["forecast"]], -1)
        t = d["horizon"][row]
        err = residual(pred, truth)[:, 0]
        print(arm, "visual", *[round(float(err[t == h].mean()), 4) for h in TIMES], flush=True)
    return {k: v.cpu().numpy() for k, v in result.items()}


def archive(d, arm, net, dest, echo):
    if dest.exists():
        require((dest / "index.json").exists(), "Incomplete export")
        return
    dest.mkdir(parents=True)
    full = replay(d, arm, net, echo=echo)
    # Row-major valid entries, split into one file per group block. The
    # bitmask is an independent record of duplicates and route order.
    b = d["valid"].view(-1, K, R, R)
    records = []
    start = 0
    for k, part in enumerate(b.split(480)):
        mask = part.cpu().numpy()
        end = start + int(mask.sum())
        name = dest / f"block{k:03d}.npz"
        np.savez_compressed(name, valid=mask, **{k: v[start:end] for k, v in full.items()})
        records.append(dict(block=k, count=end - start, sha256=sha(name)))
        start = end
    require(start == len(full["forecast"]), "Prediction count")
    write(dest / "index.json", records)


def run(split, device, arms, seeds, folder, dest, echo):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    d = load(split, device, ground=False)
    where = dest / split
    where.mkdir(parents=True, exist_ok=True)
    config = dict(
        source=sha(__file__),
        groups=list(SPLITS[split]),
        times=list(TIMES),
        cache=sha(DEST / "format.json"),
        blocks=sha(DEST / f"{split}.json"),
    )
    cfg = where / "settings.json"
    if not cfg.exists():
        write(cfg, config)
    require(read(cfg) == config, "Configuration changed")
    for arm in arms:
        if arm in BASELINES:
            archive(d, arm, None, where / arm, echo)
            continue
        for seed in seeds:
            print(split, arm, seed, flush=True)
            net = restore(folder, arm, seed, device)
            archive(d, arm, net, where / f"{arm}_{seed}", echo)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=SPLITS)
    cli.add_argument("--arms", nargs="+", choices=[*BASELINES, *ARMS], default=[*BASELINES, *ARMS])
    cli.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=[0])
    cli.add_argument("--folder", type=Path, default=OUT)
    cli.add_argument("--dest", type=Path, default=ROOT)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--echo", action="store_true")
    run(**vars(cli.parse_args()))
