"""Fit a shared image motion response and a table of traversable appearances.

Use only the same restricted RGB windows and recorded commands as the base
network. No trajectories, rooms or simulator masks from the transfer tasks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import SIDE, TASKS, check, digest, signature
from .parts_cache import FOLDER
from .plain import DEFAULT, SEEDS

SAMPLES = 8192
PALETTE = Path("benchmarks/shared/palette.json")
BINS = 24


def nearest(rgb, centers):
    flat = rgb.reshape(-1, 3).astype(np.float32)
    key = centers.astype(np.float32)
    return np.argmin((key * key).sum(1) - 2 * (flat @ key.T), axis=1).reshape(rgb.shape[:-1])


def windows(task, global_record, roles, colors, rng):
    rec = global_record[task]
    with np.load(FOLDER / (task + ".npz"), allow_pickle=False) as f:
        y, a, r, j = [f[k] for k in ("y", "actions", "rows", "valid")]
    check(
        signature(y) == roles[task]
        and signature(a) == rec["action_sha256"]
        and signature(r) == rec["source_rows"]
        and signature(r[j]) == rec["window_rows"],
        "Mismatched training features",
    )
    take = rng.choice(j, size=SAMPLES, replace=False)
    rows = r[take]
    check(np.array_equal(r[take + 25], rows + 25), "Boundary crossing")
    info = y[take[:, None] + np.arange(0, 26, 5), :, :4].astype(np.float64)
    actions = a[take[:, None] + np.arange(25)].reshape(SAMPLES, 5, 5, 5).sum(2, dtype=np.float64)
    images = np.load(
        Path("data") / f"{task}.rgb{SIDE}_{rec['prefix']}.npy", mmap_mode="r", allow_pickle=False
    )
    check(signature(images[rec["probe_rows"]]) == rec["small_rgb"], "Image cache")
    # Compare the appearance of positions subsequently visited by a tracked
    # feature with a random sample from that same initial image.
    xy = np.rint((info[:, 1:, :, 1:3] + 1) * (SIDE - 1) * 0.5).astype(int).clip(0, SIDE - 1)
    jx, jy = rng.integers(0, SIDE, size=(2, len(rows), 96))
    initial = images[rows]
    background = nearest(initial[np.arange(len(rows))[:, None], jy, jx], colors)
    patches = initial[np.arange(len(rows))[:, None, None], xy[..., 1], xy[..., 0]]
    positive = np.empty(xy.shape[:-1], np.int64)
    for lo in range(0, len(rows), 512):
        positive[lo : lo + 512] = nearest(patches[lo : lo + 512], colors)
    return (info, actions, background, positive), dict(
        rows=signature(rows), pixels=signature(initial)
    )


def regress(u, v):
    # The response should also explain held-back windows in the fitting set.
    cut = len(u) * 3 // 4
    train, target = u[:cut].reshape(-1, 5), v[:cut].reshape(-1, 2)
    test, truth = u[cut:].reshape(-1, 5), v[cut:].reshape(-1, 2)
    weights = np.ones((len(train), 1))
    for _ in range(6):
        q = (weights * train).T
        k = np.linalg.solve(q @ train + np.eye(5) * 0.0001, q @ target)
        err = np.linalg.norm(train @ k - target, axis=1, keepdims=True)
        weights = 0.005 / np.maximum(0.005, err)
    signal = np.square(truth).sum()
    score = 1 - np.square(test @ k - truth).sum() / max(signal, 1e-6)
    return k, float(np.clip(score, 0.0, 1.0))


def statistics(info, u, bg, future, rng):
    order = rng.permutation(len(info))
    kernel = np.zeros((BINS, 5, 2))
    qualities = np.zeros(BINS)
    sample = np.zeros(BINS, dtype=np.int64)
    context = np.zeros((BINS, BINS))
    next_region = np.zeros_like(context)
    radius = np.zeros(BINS)
    for k in range(BINS):
        view = info[:, :, k]
        valid = (
            (view[..., 0].min(1) > 1.4)
            & (view[..., 0].std(1) < 0.30)
            & (view[..., 3].max(1) < 0.16)
        )
        idx = order[valid[order]]
        sample[k] = len(idx)
        if len(idx) < SAMPLES // 10:
            continue
        delta = np.diff(view[idx, :, 1:3], axis=1)
        kernel[k], qualities[k] = regress(u[idx], delta)
        radius[k] = np.median(view[idx, 0, 3])
        distance = np.linalg.norm(view[idx, 1:, 1:3] - view[idx, :1, 1:3], axis=2)
        moving = distance > radius[k] * 2
        if moving.sum() < SAMPLES // 20:
            continue
        context[k] = np.bincount(bg[idx].ravel(), minlength=BINS)
        next_region[k] = np.bincount(future[idx, :, k][moving], minlength=BINS)
    return dict(
        kernel=kernel,
        quality=qualities,
        samples=sample,
        context=context,
        visited=next_region,
        radius=radius,
    )


def fit(seed, dest):
    torch.set_num_threads(2)
    rng = np.random.default_rng(469156 + seed)
    model = DEFAULT / f"tracker_shared_full_{seed}_local.pt"
    origin = DEFAULT / f"shared_full_{seed}.pt"
    basis = DEFAULT / f"roles_{seed}.pt"
    source = torch.load(origin, weights_only=True, map_location="cpu")["data"]
    roles = torch.load(basis, weights_only=True, map_location="cpu")["signatures"]
    color = np.array(json.loads(PALETTE.read_bytes())["centers"])
    out = dest / f"mobility_{seed}.pt"
    check(not out.exists(), "Fit exists")
    packs, records = [], {}
    for task in TASKS:
        p, records[task] = windows(task, source, roles, color, rng)
        packs.append(p)
    values = statistics(*[np.concatenate(g) for g in zip(*packs, strict=True)], rng)
    parent = torch.load(model, weights_only=True, map_location="cpu")
    check(
        parent["source"][origin.name] == digest(origin)
        and parent["source"][basis.name] == digest(basis),
        "Unmatched parent",
    )
    receipt = dict(
        seed=seed,
        samples=SAMPLES,
        windows=records,
        parent=digest(model),
        source=digest(__file__),
        palette=digest(PALETTE),
    )
    packet = {
        **parent,
        "mobility": {k: torch.from_numpy(v).float() for k, v in values.items()},
        "calibration": receipt,
    }
    dest.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        torch.save(packet, f)
    for k in np.flatnonzero(values["quality"] > 0.65):
        v = values["visited"][k]
        c = values["context"][k]
        like = (v + 1) / (v.sum() + BINS) / ((c + 1) / (c.sum() + BINS))
        print(
            k,
            round(values["quality"][k], 3),
            values["samples"][k],
            np.linalg.svd(values["kernel"][k], compute_uv=False).round(4),
            np.flatnonzero((like < 0.10) & (c > c.sum() * 0.01)),
        )
    print("Saved", out, digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, default=0)
    cli.add_argument("--dest", type=Path, default=DEFAULT)
    fit(**vars(cli.parse_args()))
