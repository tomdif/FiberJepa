"""Causal phone and watch samples for a nonrobotic transfer test on WISDM.

Use the raw accelerometer and gyroscope only. No demographic information,
identity, feature-engineered records, absolute timestamps or device names
enter the model. A watch from an unseen person is a separate holdout.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .download import digest, fetch
from .robot_data import ensure, store, valid_rows

URL = "https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip"
SIZE = 310292805
SHA = "6e0147f181d8f5275918db65eeb9dc842a0185d37cb6b2f30cbf74ee6e205469"
LETTERS = "ABCDEFGHIJKLMOPQRS"
NAMES = (
    "walking",
    "jogging",
    "using stairs",
    "sitting",
    "standing",
    "typing",
    "brushing teeth",
    "eating soup",
    "eating chips",
    "eating pasta",
    "drinking",
    "eating a sandwich",
    "kicking",
    "playing catch",
    "dribbling",
    "writing",
    "clapping",
    "folding clothes",
)
TICK = 50_000_000
AGE = 75_000_000
HISTORY = 63
SEED = 381137


def people():
    order = np.random.default_rng(SEED).permutation(np.arange(1600, 1651)).tolist()
    return dict(
        train=sorted(order[:33]),
        dev=sorted(order[33:42]),
        test=sorted(order[42:]),
        watch=sorted(order[42:]),
    )


def raw(archive, device, sensor, user):
    path = f"wisdm-dataset/raw/{device}/{sensor}/data_{user}_{sensor}_{device}.txt"
    body = archive.read(path)
    dtype = [
        ("subject", "i4"),
        ("code", "S1"),
        ("stamp", "i8"),
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
    ]
    table = np.loadtxt(io.BytesIO(body.replace(b";", b"")), dtype=dtype, delimiter=",")
    ensure((table["subject"] == user).all(), "Wrong participant " + path)
    ensure(set(table["code"].tolist()) <= set(k.encode() for k in LETTERS), "Unknown activity")
    return table


def unique(table, code):
    """Order readings by the hardware clock and coalesce exact replays."""
    sub = table[table["code"] == code.encode()]
    t = sub["stamp"]
    order = np.argsort(t, kind="stable")
    t = t[order]
    x = np.column_stack([sub[k][order] for k in ("x", "y", "z")])
    ensure(np.isfinite(x).all(), "Nonfinite raw observations")
    if len(t) == 0:
        return t, x
    equal = np.diff(t) == 0
    conflict = equal & (x[1:] != x[:-1]).any(1)
    ensure(not conflict.any(), "Conflicting readings at one timestamp")
    keep = np.r_[True, ~equal]
    return t[keep], x[keep]


def align(accel, gyro):
    """Read both instruments at 20 Hz, never looking past a requested tick.

    Generate only ticks near a measurement. This also bounds allocation if
    two recording runs have a long idle gap. Keep gaps in the grid indices.
    """
    ta, xa = accel
    tg, xg = gyro
    if not len(ta) or not len(tg):
        return np.empty(0, np.int64), np.empty((0, 6), np.float32)
    first = ((ta - ta[0]) + TICK - 1) // TICK
    ticks = np.unique(np.concatenate([first, first + 1]))
    stamp = ta[0] + TICK * ticks
    a = np.searchsorted(ta, stamp, side="right") - 1
    g = np.searchsorted(tg, stamp, side="right") - 1
    keep = (
        (a >= 0)
        & (g >= 0)
        & (stamp <= min(ta[-1], tg[-1]))
        & (stamp - ta[a] <= AGE)
        & (stamp - tg[g] <= AGE)
    )
    ensure((ta[a[keep]] <= stamp[keep]).all() and (tg[g[keep]] <= stamp[keep]).all(), "Future IMU")
    return ticks[keep], np.column_stack((xa[a[keep]], xg[g[keep]]))


def participant(archive, user, device):
    a, g = (raw(archive, device, k, user) for k in ("accel", "gyro"))
    observations = []
    for i, c in enumerate(LETTERS):
        step, x = align(unique(a, c), unique(g, c))
        episode = (user - 1600) * len(LETTERS) + i
        ids = np.full(len(x), episode, np.int32)
        if len(x) < HISTORY + 9 or not len(valid_rows(ids, step, history=HISTORY)):
            continue
        observations.append(
            dict(episode=ids, step=step, state=x, label=np.full(len(x), i, np.int16))
        )
    return observations


def pack(root, out, download):
    path = root / "WISDM.zip"
    fetch((URL, path, SIZE, SHA), not download)
    folder = out / "wisdm"
    index = {}
    with ZipFile(path) as outer, ZipFile(io.BytesIO(outer.read("wisdm-dataset.zip"))) as archive:
        labels = archive.read("wisdm-dataset/activity_key.txt").decode()
        ensure(
            "".join(s.split("=")[-1].strip() for s in labels.splitlines() if s.strip()) == LETTERS,
            "Activity key",
        )
        for split, participants in people().items():
            device = "watch" if split == "watch" else "phone"
            parts = []
            for user in participants:
                parts.extend(participant(archive, user, device))
            whole = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
            rows = valid_rows(whole["episode"], whole["step"], history=HISTORY)
            episodes = whole["episode"][rows]
            ensure(
                set(1600 + episodes // len(LETTERS)) == set(participants),
                "Participant without a window",
            )
            ensure(
                np.array_equal(np.unique(whole["label"][rows]), np.arange(len(LETTERS))),
                "Missing activity",
            )
            file = folder / (split + ".npz")
            store(file, **whole)
            index[split] = dict(
                people=participants,
                device=device,
                series=len(parts),
                ticks=len(whole["episode"]),
                windows=len(rows),
                series_by_class=np.bincount(
                    np.unique(episodes) % len(LETTERS), minlength=len(LETTERS)
                ).tolist(),
                sha256=digest(file),
            )
            print(split, len(participants), len(parts), len(rows), digest(file), flush=True)
    (folder / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    (folder / "labels.json").write_text(json.dumps(NAMES, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("sources"))
    p.add_argument("--out", type=Path, default=Path("scratch/joint"))
    p.add_argument("--download", action="store_true")
    pack(**vars(p.parse_args()))
