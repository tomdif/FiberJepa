"""Fit reversible event predictors from offline play. No location or wiring tables."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from fiberjepa import reflections

from . import protocol as p

SOURCE = "https://rail.eecs.berkeley.edu/datasets/ogbench/puzzle-4x6-play-v0.npz"
PIN = "8d3de9cad77874484367d492540baac385cb487cf94b2649547770bf7d0b6c9f"
PLAY = Path("sources/board") / SOURCE.rsplit("/", 1)[-1]
ROOT = p.ROOT / "lights"
FIT = ROOT / "events.npz"
SIZE = 24
COUNT = 16
PREFIXES = (4, 8, 12, 16, 32, 64, 100)
START = 100
END = 300
SEED = 5842619
LENGTH = 1001
ASSUMPTIONS = ("reflection", "orthogonal", "linear")


def checksum(path):
    h = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def encode(bits, basis):
    return (1.0 - 2.0 * np.asarray(bits, dtype=float)) @ basis


def mix():
    # Dense, fixed, independent of training examples and world topology.
    q, r = np.linalg.qr(np.random.default_rng(SEED).normal(size=(SIZE, SIZE)))
    return q * np.sign(np.diag(r))[None]


def switches(x):
    field = x[..., 19:].reshape(*x.shape[:-1], SIZE, 4)
    return field[..., 1].astype(np.int8), field[..., 2]


def events(path):
    p.check(checksum(path) == PIN, "Changed play archive")
    with np.load(path, allow_pickle=False) as f:
        length = END * LENGTH
        x = f["observations"][:length].copy()
        end = f["terminals"][:length].reshape(-1)
    p.check(x.shape == (length, 19 + SIZE * 4) and np.isfinite(x).all(), "Unexpected board")
    np.testing.assert_array_equal(np.flatnonzero(end), np.arange(LENGTH - 1, length, LENGTH))
    bits, depth = switches(x)
    np.testing.assert_array_equal(bits, x[:, 20::4])
    change = np.any(bits[1:] != bits[:-1], 1) & (end[:-1] == 0)
    idx = np.flatnonzero(change) + 1
    event = depth[idx].argmin(1)
    return dict(
        episode=idx // LENGTH,
        arm=x[idx, 12:18].astype(float),
        event=event,
        start=bits[idx - 1],
        stop=bits[idx],
    )


def select(d, lo, hi):
    ran = (d["episode"] >= lo) & (d["episode"] < hi)
    return {k: v[ran] for k, v in d.items()}


def positions(d):
    """Infer button poses from the measured arm exactly when the observations change."""
    x = d["arm"]
    pose = np.stack([np.median(x[d["event"] == j], axis=0) for j in range(SIZE)])
    p.check(np.isfinite(pose).all(), "Missing button")
    xyz = pose[:, :3] * 0.1 + [0.425, 0, 0]
    yaw = np.arctan2(pose[:, 4], pose[:, 3])
    return xyz, yaw


def train(d, basis, method="reflection"):
    return reflections.fit(
        encode(d["start"], basis), encode(d["stop"], basis), d["event"], SIZE, method=method
    )


def predict(a, mats, basis):
    z = encode(a["start"], basis)
    y = encode(a["stop"], basis)
    pred = np.einsum("ni,nij->nj", z, mats[a["event"]])
    err = np.linalg.norm(pred - y, axis=1)
    bits = (pred @ basis.T < 0).astype(np.int8)
    return dict(
        exact=int(np.all(bits == a["stop"], axis=1).sum()),
        bits=int((bits == a["stop"]).sum()),
        error=float(err.mean()),
        within=int((err < 1e-6).sum()),
        worst=float(err.max()),
    )


def mask(d):
    # An explicit symbolic alternative. Infer the most frequent per-coordinate
    # change for each event from the same pairs in the original binary coordinates.
    flips = d["start"] != d["stop"]
    return np.stack([np.mean(flips[d["event"] == j], axis=0) > 0.5 for j in range(SIZE)])


def fit(data=PLAY):
    p.check(not FIT.exists(), "Model already fitted")
    d = events(data)
    basis = mix()
    vals = select(d, START, END)
    subset = select(d, 0, COUNT)
    xyz, yaw = positions(subset)
    models = {}
    for count in PREFIXES:
        a = select(d, 0, count)
        results = {}
        for method in ASSUMPTIONS:
            m, ranks = train(a, basis, method)
            results[method] = dict(**predict(vals, m, basis), **reflections.diagnostics(m))
        models[str(count)] = dict(
            train=len(a["event"]),
            n_per_event=np.bincount(a["event"], minlength=SIZE).tolist(),
            ranks=ranks.tolist(),
            results=results,
        )
        print(
            count,
            len(a["event"]),
            [results[k]["exact"] for k in ASSUMPTIONS],
            len(vals["event"]),
            flush=True,
        )
    mats, ranks = train(subset, basis)
    flip = mask(subset)
    pred = vals["start"] ^ flip[vals["event"]]
    baseline = int(np.all(pred == vals["stop"], axis=1).sum())
    FIT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        FIT,
        basis=basis,
        operators=mats,
        rank=ranks,
        pose=xyz,
        yaw=yaw,
        bit_change=flip,
        exposure=np.bincount(subset["event"], minlength=SIZE),
    )
    meta = dict(
        source=SOURCE,
        sha256=PIN,
        model=p.digest(FIT),
        code=p.digest(__file__),
        method=p.digest(reflections.__file__),
        episodes=COUNT,
        train=len(subset["event"]),
        range=[START, END],
        test=len(vals["event"]),
        symbolic=baseline,
        ablation=models,
    )
    FIT.with_suffix(".json").write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
    print(verify()[1]["model"], flush=True)


def verify():
    meta = json.loads(FIT.with_suffix(".json").read_text())
    p.check(
        meta["model"] == p.digest(FIT)
        and meta["code"] == p.digest(__file__)
        and meta["method"] == p.digest(reflections.__file__)
        and meta["sha256"] == PIN
        and meta["source"] == SOURCE
        and meta["episodes"] == COUNT,
        "Changed fit",
    )
    with np.load(FIT, allow_pickle=False) as f:
        m = dict(f)
    p.check(all(np.isfinite(a).all() for a in m.values()), "Nonfinite measurements")
    np.testing.assert_allclose(m["basis"].T @ m["basis"], np.eye(SIZE), rtol=0, atol=1.0e-11)
    p.check(
        m["operators"].shape == (SIZE, SIZE, SIZE)
        and m["rank"].shape == (SIZE,)
        and m["exposure"].min() > 0
        and int(m["exposure"].sum()) == meta["train"],
        "Incorrect fit shape",
    )
    return m, meta


if __name__ == "__main__":
    p0 = argparse.ArgumentParser(description=__doc__)
    p0.add_argument("--fit", action="store_true")
    a0 = p0.parse_args()
    if a0.fit:
        fit()
    else:
        print(verify()[1]["model"])
