"""Predict post-contact RGB features from a standardized strike and release.

Coordinates follow the line from the object centroid to the tip. Only the
supporting contour in that frame, relative distances and effective strike
command enter training. Mirror the whole experiment for a handedness prior.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from . import omni_v12_tap_data as probes
from .omni_v12_control import atomic_save
from .omni_v12_tap_data import (
    DATA,
    PARTS,
    ROOT,
    N,
    View,
    file_digest,
    read,
    save_json,
    supports,
    unit,
)

SCALE = np.array([10.0, 10.0, 0.22], np.float32)
STEPS = 1500
ARC = np.array([1, 2, 4, 7, 11, 17, 26, 36, 54, 72])


def frame(pos):
    a = unit(pos)
    return np.stack([a, np.stack([-a[..., 1], a[..., 0]], axis=-1)], axis=-2)


def contexts(edge, rel, rg):
    # A local radial profile of the expanded silhouette.
    pos, n = edge
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    idx = np.rint(ang * len(pos) / (2 * np.pi)).astype(int) % len(pos)
    length = np.linalg.norm(pos, axis=1)
    F = frame(rel)
    perp = (F[:, 1] * n[idx]).sum(1)
    base = length[idx]
    diff = length[(idx[:, None] + ARC) % len(pos)] - base[:, None]
    ref = length[(idx[:, None] - ARC) % len(pos)] - base[:, None]
    return np.c_[
        (base - 20.0) / 8.0,
        (np.linalg.norm(rel, axis=1) - base - 2.5) / 2.0,
        np.full(len(rel), (rg - 13.0) / 4.0),
        (diff + ref) / 16.0,
        perp,
        (diff - ref) / 12.0,
    ]


def inputs(c, command, rel):
    local = np.einsum("bij,bj->bi", frame(rel), command)
    return np.c_[c, local].astype(np.float32)


def mirror(x, y):
    z = x.copy()
    q = y.copy()
    z[:, 13:24] *= -1
    z[:, -1] *= -1
    q[:, :, 1:] *= -1
    return z, q


def decode(x, g, u, rot):
    # Re-encode at the decision image. Future views are targets only.
    v = View(x[3], g)
    if not v.ok:
        return
    z = [v.previous] + [v.sense(t) for t in x[4:]]
    if any(i is None for i in z):
        return
    p = z[0][:2] - z[0][2:4]
    if np.linalg.norm(p) < 5:
        return
    c = contexts(supports(v.template), p[None], v.rg)
    feat = inputs(c, u[3:4] @ rot, p[None])[0]
    seq = np.diff(np.stack(z)[:, 2:], axis=0)
    seq[:, :2] = seq[:, :2] @ frame(p).T
    return feat, (seq / SCALE).astype(np.float32)


def prepare(j):
    cv2.setNumThreads(1)
    rows = []
    deps = {}
    steps = 0
    for part in range(PARTS):
        folder = ROOT / f"data/c{j}_{part}"
        plan = read(folder / "run.json")
        assert plan["source"] == file_digest(Path(probes.__file__))
        rot = np.array(plan["calibration"]["rotation"])
        for s in range(0, N // PARTS, 32):
            r = read(folder / f"{s}.json")
            assert r["run"] == file_digest(folder / "run.json")
            p = DATA / f"c{j}_{part}_{s}.npz"
            assert r["sha"] == file_digest(p)
            steps += sum(r["steps"])
            deps[p.name] = r["sha"]
            with np.load(p) as d:
                assert r["ids"] == d["seeds"].tolist()
                for i, x, g, u in zip(d["seeds"], d["images"], d["goal"], d["actions"], strict=True):
                    v = decode(x, g, u, rot)
                    if v is not None:
                        rows.append((i, *v))
    ids, X, Y = map(np.stack, zip(*rows))
    f = ROOT / f"features_{j}.npz"
    assert not f.exists()
    np.savez_compressed(f, ids=ids, x=X, y=Y)
    save_json(
        f.with_suffix(".json"),
        dict(source=file_digest(Path(__file__)), sha=file_digest(f), n=len(ids), deps=deps, steps=steps),
    )
    print(j, len(ids), X.shape, np.median(abs(Y), axis=(0, 1)), flush=True)


def model():
    return nn.Sequential(
        nn.Linear(26, 96),
        nn.SiLU(),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, 12),
    )


def train(seed, kind):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs = []
    ys = []
    ids = []
    proof = {}
    for j in range(1, 4):
        f = ROOT / f"features_{j}.npz"
        m = read(f.with_suffix(".json"))
        assert m["sha"] == file_digest(f) and m["source"] == file_digest(Path(__file__))
        proof[str(j)] = file_digest(f.with_suffix(".json"))
        with np.load(f) as d:
            xs.append(d["x"])
            ys.append(d["y"])
            ids.append(d["ids"])
    ids, X, Y = map(np.concatenate, [ids, xs, ys])
    tr = np.where(ids % 5 != 0)[0]
    te = np.where(ids % 5 == 0)[0]
    x = X[tr].copy()
    y = Y[tr].copy()
    if kind == "shuffle":
        x[:, -2:] = x[rng.permutation(len(x)), -2:]
    a, b = mirror(x, y)
    x = torch.tensor(np.concatenate([x, a]))
    y = torch.tensor(np.concatenate([y, b]))
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.008)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0002)
    for _ in range(STEPS):
        i = torch.randint(len(x), (192,))
        p = net(x[i]).reshape(-1, 4, 3)
        err = p - y[i]
        loss = torch.sqrt(0.01 + err.square()).mean() + torch.sqrt(0.01 + err.mean(1).square()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        decay.step()
    with torch.no_grad():
        err = (net(torch.tensor(X[te])).view(-1, 4, 3).numpy() - Y[te]) * SCALE
    f = ROOT / f"{kind}_{seed}.pt"
    assert not f.exists()
    atomic_save(f, net.state_dict())
    # One displacement vector after four frames, averaged over held-out trials.
    metrics = {}
    for j in range(1, 4):
        e = err[ids[te] // 10000 == probes.BASE // 10000 + j].sum(1)
        metrics[str(j)] = [len(e), float(np.linalg.norm(e[:, :2], axis=1).mean()), float(abs(e[:, 2]).mean())]
    rec = dict(
        source=file_digest(Path(__file__)),
        deps=proof,
        steps=STEPS,
        params=sum(t.numel() for t in net.parameters()),
        sha=file_digest(f),
        kind=kind,
        seed=seed,
        n_train=len(tr),
        n_valid=len(te),
        metrics=metrics,
    )
    save_json(f.with_suffix(".json"), rec)
    print(kind, seed, metrics, flush=True)


def load(seed, kind="paired"):
    f = ROOT / f"{kind}_{seed}.pt"
    info = read(f.with_suffix(".json"))
    assert info["source"] == file_digest(Path(__file__)) and info["sha"] == file_digest(f)
    m = model()
    m.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
    return m.eval(), info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prepare", type=int, choices=range(1, 4))
    p.add_argument("--kind", choices=["paired", "shuffle"])
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.prepare:
        prepare(a.prepare)
    else:
        train(a.seed, a.kind)
