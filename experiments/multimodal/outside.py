"""Frozen forecasts and explicit, causal context fitting on unfamiliar sensor streams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint
from fiber.multimodal.context import PairedContext

from . import audit, outside_data, tables, train
from .download import digest
from .robot_data import ensure, store

FOLDER = audit.ROOT / "outside"
HISTORY = 64
HORIZONS = (1, 4, 8)
BLOCK = 64
LOOKBACK = 512
CAPACITY = 256
RIDGE = 0.02
INPUTS = {
    "recent": ("last", "deltas", "history"),
    "numeric": ("last", "deltas", "history", "forecast"),
    "latent": ("last", "deltas", "history", "latent"),
    "joint": ("last", "deltas", "history", "forecast", "latent"),
}
PREFIX = {
    "prefix": ("last", "deltas"),
    "prefix_numeric": ("last", "deltas", "forecast"),
    "prefix_latent": ("last", "deltas", "latent"),
    "prefix_joint": ("last", "deltas", "forecast", "latent"),
}
METHODS = ("repeat", "day", *PREFIX, "frozen", "reverse", *INPUTS)


def source():
    return {
        str(p): digest(p)
        for p in (
            Path("experiments/multimodal/outside.py"),
            Path("fiber/multimodal/context.py"),
            Path("experiments/multimodal/outside_data.py"),
        )
    }


def histories(x, t):
    return x[t[:, None] + torch.arange(1 - HISTORY, 1)]


def changes(x, t):
    return x[t[:, None] + torch.tensor(HORIZONS)] - x[t, None, :]


def known(x):
    finite = x.isfinite().all(-1)
    idx = torch.arange(HISTORY - 1, len(x) - HORIZONS[-1])
    return idx[finite[idx] & finite[idx[:, None] + torch.tensor(HORIZONS)].all(1)]


def simple(x, t):
    """Features from the same 64 readings. Replace missing older values by the current one."""
    last = x[t]
    before = x[t[:, None] - torch.tensor((1, 2, 4, 8, 16, 32, 63))]
    dif = (before - last[:, None, :]).nan_to_num()
    return dict(last=last, deltas=dif.flatten(1))


def forecast(model, x, t, device, reverse=False):
    rows, latent = [], []
    for selection in t.split(256):
        data = histories(x, selection).to(device)
        if reverse:
            data = data.flip(-1)
        output = model(
            {"state": Signal(data, channels=data.isfinite())},
            [("state", h) for h in HORIZONS],
        )
        v = output.values[:, :, : x.size(-1)].cpu()
        rows.append(v.flip(-1) if reverse else v)
        latent.append(output.latent.cpu())
    return torch.cat(rows) - x[t, None, :], torch.cat(latent)


def support(candidates, start):
    """Eligibility depends only on pairs whose last requested reading has already arrived."""
    return candidates[(candidates >= start - LOOKBACK) & (candidates + HORIZONS[-1] <= start)][
        -CAPACITY:
    ]


def read(terms, keys, t, count, values, start, capacity=CAPACITY):
    model = PairedContext.fit(
        [terms[k][:count] for k in keys],
        values.flatten(1),
        available=t[:count] + HORIZONS[-1],
        at=start,
        capacity=capacity,
        ridge=RIDGE,
    )
    return model.predict([terms[k][count:] for k in keys], at=start).view(
        -1, len(HORIZONS), values.size(-1)
    )


def groups(x, part):
    start, end = outside_data.bounds(len(x))[part]
    complete = known(x)
    for first in range(start, end - HORIZONS[-1], BLOCK):
        prior = support(complete, first)
        last = min(end - HORIZONS[-1], first + BLOCK)
        # Never condition forecast submission on the presence of future labels.
        q = torch.arange(first, last)
        q = q[x[q].isfinite().all(-1)]
        if len(q) and len(prior) >= 32:
            yield first, prior, q


@torch.inference_mode()
def evaluate(model, x, part, day, device):
    """Store a loss only after every prediction for that block has been made."""
    ensure(part in ("dev", "test") and day >= HORIZONS[-1], "Invalid split or observation delay")
    lo, hi = outside_data.bounds(len(x))[part]
    ensure(lo >= LOOKBACK + HISTORY and lo + HORIZONS[-1] <= hi, "Short recording")
    prefix_end = outside_data.bounds(len(x))["prefix"][1]
    past = known(x[:prefix_end])
    terms = simple(x, past)
    base, z = forecast(model, x, past, device)
    terms.update(forecast=base.flatten(1), latent=z.flatten(1))
    target = changes(x, past).flatten(1)
    static = {
        name: PairedContext.fit(
            [terms[k] for k in keys],
            target,
            available=past + HORIZONS[-1],
            at=prefix_end,
            capacity=len(past),
            ridge=RIDGE,
        )
        for name, keys in PREFIX.items()
    }
    del base, z, terms
    # Batch inference still uses only history through each row's own origin.
    idx = torch.arange(lo - LOOKBACK, hi - HORIZONS[-1])
    idx = idx[x[idx].isfinite().all(-1)]
    nums, embeddings = forecast(model, x, idx, device)
    reversed_num = forecast(model, x, idx, device, True)[0]
    result = []
    for start, pairs, q in groups(x, part):
        t = torch.cat((pairs, q))
        loc = torch.searchsorted(idx, t)
        ensure(torch.equal(idx[loc], t), "Missing forecast")
        n = len(pairs)
        terms = simple(x, t)
        history = histories(x, t)
        flags = history.isfinite()
        history = torch.cat(((history - x[t, None, :]).nan_to_num(), flags.float()), -1)
        y = changes(x, pairs)
        hold = torch.zeros_like(nums[loc[n:]])
        last_day = (x[q[:, None] + torch.tensor(HORIZONS) - day] - x[q, None, :]).nan_to_num()
        terms.update(
            history=history.flatten(1),
            forecast=nums[loc].flatten(1),
            latent=embeddings[loc].flatten(1),
        )
        pred = dict(repeat=hold, day=last_day)
        for name, keys in PREFIX.items():
            pred[name] = static[name].predict([terms[k][n:] for k in keys], at=start).view_as(hold)
        pred.update(frozen=nums[loc[n:]], reverse=reversed_num[loc[n:]])
        for name, keys in INPUTS.items():
            pred[name] = read(terms, keys, t, n, y, start)
        ensure(tuple(pred) == METHODS, "Comparison changed")
        truth = changes(x, q)
        scored = truth.isfinite().all((1, 2))
        if not scored.any():
            continue
        errors = torch.stack([(guess - truth).square().mean(-1) for guess in pred.values()], -1)
        result.append(
            dict(
                origin=q[scored].numpy().astype("<i4"),
                block=np.full(int(scored.sum()), start, dtype="<i4"),
                latest=np.full(int(scored.sum()), int(pairs[-1]) + HORIZONS[-1], dtype="<i4"),
                pairs=np.full(int(scored.sum()), n, dtype="<i2"),
                squared=errors[scored].numpy().astype("<f4"),
            )
        )
    return {k: np.concatenate([r[k] for r in result]) for k in result[0]}


def test(path, split, device, root, output):
    ident = tables.identity(path.stem)
    pack = load_checkpoint(path, device=device, sha256=ident)
    dataset = audit.record(outside_data.INDEX)
    for name, meta in dataset.items():
        dest = output / path.stem / split / (name + ".npz")
        f = dest.with_suffix(".json")
        ref = dict(
            name=name,
            model=ident,
            split=split,
            series=meta["sha256"],
            implementation=source(),
            block=BLOCK,
            capacity=CAPACITY,
            ridge=RIDGE,
            history=HISTORY,
            lookback=LOOKBACK,
            horizons=list(HORIZONS),
            methods=list(METHODS),
            device=str(device),
            torch=str(torch.__version__),
        )
        if f.exists():
            ensure(audit.record(f) == dict(ref, ledger=digest(dest)), "Different existing results")
            continue
        x = torch.from_numpy(outside_data.load(name, root))
        data = evaluate(pack.model, x, split, 1440 // meta["minutes"], device)
        store(dest, **data)
        with f.open("x") as handle:
            handle.write(json.dumps(dict(ref, ledger=digest(dest)), indent=2) + "\n")
        scores = np.sqrt(data["squared"][:, -1].mean(0))
        print(path.stem, split, name, len(data["origin"]), scores.round(4).tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--root", type=Path, default=outside_data.ROOT)
    p.add_argument("--output", type=Path, default=FOLDER)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    train.setup(torch.device(a.device), 0)
    for path in a.models:
        test(path, a.split, a.device, a.root, a.output)
