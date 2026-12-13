"""Can we decode friction, and can the same visual evidence predict future motion?"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import require, sha, write
from fiber.pro.model import local

from .collect import FRICTION, STEPS
from .data import BATCH, HELD, LEARN, OUT, ROOT, pack, read_groups, sequence, teacher
from .fit import restore
from .model import MODES, advance, normalize

OFFSETS = (4, 8, 12)
AHEAD = (1, 3, 6, 9)
TIMES = (4, 8, 12, 16, 21)
RIDGE = 0.001
REPORT = Path("benchmarks/slip/forecast.json")


def linear(x, y, rate=RIDGE):
    """Fit an intercept and ridge slope on one independent calibration split."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    center = x.mean(0)
    scale = x.std(0).clip(1e-6)
    z = (x - center) / scale
    beta = np.linalg.solve(
        (z.T @ z) / len(z) + rate * np.eye(z.shape[1]), z.T @ (y - y.mean()) / len(z)
    )
    w = beta / scale
    return y.mean() - center @ w, w


def fit_probe(train, test):
    target = np.repeat(FRICTION, BATCH)
    train_y = np.tile(target, len(train) // len(target))
    valid_y = np.tile(target, len(test) // len(target))
    results = {}
    for i, step in enumerate(TIMES):
        intercept, w = linear(train[:, i], train_y)
        yhat = test[:, i].astype(np.float64) @ w + intercept
        error = yhat - valid_y
        rss = np.mean(error**2)
        ratio = 1 - rss / valid_y.var()
        results[str(step)] = dict(
            n=len(valid_y),
            r2=ratio,
            mae=float(abs(error).mean()),
            predicted_mean_by_grip=[float(yhat[valid_y == mu].mean()) for mu in FRICTION],
            mse_by_group=(error.reshape(-1, len(target)) ** 2).mean(1).tolist(),
        )
    return results


def memories(net, data):
    inc, _ = net.memory(data["f"], data["discrepancy"], data["weight"])
    return normalize(inc.cumsum(-2))


def history_at(h, times):
    """After t real actions, t-1 is the last available transition."""
    return h[:, [j - 1 for j in times]]


def residual(y, target):
    p = (y[..., 2:4] - target[..., 2:4]).norm(dim=-1)
    frame = local(y[..., 4:6], target[..., 4:6])
    turn = torch.atan2(frame[..., 1], frame[..., 0]).abs()
    combined = (p.square() + (24.5 * turn).square()).sqrt()
    return torch.stack((combined, p, turn * (180 / math.pi)), dim=-1)


def forecasts(base, net, state, action, history):
    """Use the same past for every step of a multi-command open-loop forecast."""
    q = state[:, OFFSETS].flatten(0, 1)
    context = None if history is None else history_at(history, OFFSETS).flatten(0, 1)
    actions = torch.stack([action[:, j : j + max(AHEAD)] for j in OFFSETS], 1).flatten(0, 1)
    errs = []
    for h, u in enumerate(actions.unbind(1), 1):
        if net is None:
            q, _ = base.step(q, u)
        else:
            q, _, _ = advance(net, base, q, u, context)
        if h in AHEAD:
            y = state[:, [t + h for t in OFFSETS]]
            errs.append(residual(q.view_as(y), y))
    return torch.stack(errs, 2)


def table(errors):
    v = np.concatenate(errors).reshape(-1, len(FRICTION), BATCH, len(OFFSETS), len(AHEAD), 3)
    require(np.isfinite(v).all(), "Nonfinite forecast")
    result = {}
    for k, h in enumerate(AHEAD):
        r = v[..., k, :].astype(np.float64)
        result[str(h)] = dict(
            count=int(r[..., 0].size),
            combined=float(r[..., 0].mean()),
            center_px=float(r[..., 1].mean()),
            angle_deg=float(r[..., 2].mean()),
            by_grip=r.mean((0, 2, 3)).tolist(),
            combined_by_group=r[..., 0].mean((1, 2, 3)).tolist(),
        )
    return result


@torch.no_grad()
def run(directory, folder, device, seed, out):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    base = teacher(device)
    checks = {}
    models = {}
    receipt = None
    for name in MODES:
        path = folder / f"{name}_{seed}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=True)
        require(ck["training"] == list(LEARN) and ck["seed"] == seed, "Wrong practice groups")
        require(receipt is None or ck["receipt"] == receipt, "Unmatched training sequence")
        receipt = ck["receipt"]
        checks[name] = sha(path)
        models[name] = restore(path, device, name)
    context = {tag: [] for tag in models}
    target = {tag: [] for tag in models}
    errors = {tag: [] for tag in ["tempo", *models, "forget"]}
    for ids, holder in ((LEARN[-64:], context), (HELD, target)):
        for batch in read_groups(ids, directory):
            s, a, load, mu = sequence(*batch, device)
            data = pack(base, s, a, load, mu)
            if holder is target:
                errors["tempo"].append(forecasts(base, None, s, a, None).cpu().numpy())
            for tag, net in models.items():
                memory = memories(net, data)
                if not MODES[tag][0]:
                    memory.zero_()
                holder[tag].append(history_at(memory, TIMES).cpu().numpy())
                if holder is target:
                    errors[tag].append(forecasts(base, net, s, a, memory).cpu().numpy())
                    if tag == "shear":
                        blank = torch.zeros_like(memory)
                        errors["forget"].append(forecasts(base, net, s, a, blank).cpu().numpy())
        print("calibration" if holder is context else "validation", len(ids), flush=True)
    result = dict(
        checkpoints=checks,
        practice=sha(directory / "index.json"),
        fit=seed,
        steps=STEPS,
        calibration=list(LEARN[-64:]),
        held=list(HELD),
        offsets=list(OFFSETS),
        probe={
            tag: fit_probe(np.concatenate(context[tag]), np.concatenate(target[tag]))
            for tag in models
        },
        motion={tag: table(values) for tag, values in errors.items()},
    )
    for k, r in result["motion"].items():
        score = result["probe"].get(k, {})
        print(
            k,
            *[round(float(score[str(t)]["r2"]), 3) for t in TIMES if score],
            "errors",
            *[round(r[str(h)]["combined"], 4) for h in AHEAD],
            flush=True,
        )
    out.parent.mkdir(exist_ok=True, parents=True)
    write(out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory", type=Path, default=ROOT)
    cli.add_argument("--folder", type=Path, default=OUT)
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--out", type=Path, default=REPORT)
    run(**vars(cli.parse_args()))
