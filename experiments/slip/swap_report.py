"""Group-paired forecast contrasts from the contact-memory swap experiment."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from experiments.tempo.tournament import LANES, REPEATS
from experiments.transfer.records import read, require, sha, write

from .data import BLOCK, HELD
from .swap import DOC, FITS, HORIZONS, MODES, SLICE, G

POOL = ("own", "wrong", "path", "path_wrong", "start", "start_wrong", "zero")
FIELDS = ("group", "fit", "model", "ahead", "coefficient", "duplicates", *POOL)
PAIRS = (
    ("wrong", "own"),
    ("path_wrong", "path"),
    ("start_wrong", "start"),
    ("zero", "own"),
    ("zero", "path"),
    ("zero", "start"),
    ("path", "own"),
    ("start", "own"),
)
N = 50000
SEED = 7265127


def reduce_errors(a):
    x = a.mean(axis=(2, 3), dtype=np.float64)
    avg = []
    for j in range(0, 3 * G, G):
        avg.extend([x[:, :, j], x[:, :, j + 1 : j + G].mean(axis=2)])
    return np.stack([*avg, x[:, :, -1]], -1)


def extract(folder):
    ledger = read(Path("benchmarks/artifacts/slip-swap.json"))["files"]
    names = {f"{k}_{s}" for s in FITS for k in MODES}
    seen = set()
    buffer = io.StringIO()
    wr = csv.writer(buffer, lineterminator="\n")
    wr.writerow(FIELDS)
    for offset in range(0, len(HELD), BLOCK):
        f = folder / f"groups{offset:02d}.npz"
        key = "results/slip/swap/" + f.name
        require(ledger[key]["sha256"] == sha(f), "Batch digest")
        seen.add(key)
        with np.load(f, allow_pickle=False) as d:
            require(set(d.files) == names | {"duplicates"}, "All fits")
            dup = int(d["duplicates"])
            require(0 <= dup <= BLOCK * SLICE, "History count")
            scores = {}
            for name in names:
                a = d[name]
                require(
                    a.shape == (BLOCK, G, LANES, REPEATS, 3 * G + 1, len(HORIZONS))
                    and np.isfinite(a).all()
                    and a.min() >= 0,
                    "Forecast tensor",
                )
                scores[name] = reduce_errors(a)
            for j in range(BLOCK):
                for s in FITS:
                    for tag in MODES:
                        q = scores[f"{tag}_{s}"][j]
                        for h, t in enumerate(HORIZONS):
                            for g in range(G):
                                wr.writerow(
                                    [
                                        HELD[offset + j],
                                        s,
                                        tag,
                                        t,
                                        g,
                                        dup if (j, s, tag, h, g) == (0, 0, MODES[0], 0, 0) else 0,
                                        *(f"{v:.10f}" for v in q[g, h]),
                                    ]
                                )
    require(seen == set(ledger), "Trace coverage")
    return buffer.getvalue()


def parse(text):
    rows = csv.reader(io.StringIO(text))
    require(tuple(next(rows)) == FIELDS, "Column names")
    data = []
    duplicates = 0
    for group in HELD:
        for s in FITS:
            for tag in MODES:
                for t in HORIZONS:
                    for g in range(G):
                        row = next(rows)
                        require(row[:5] == list(map(str, (group, s, tag, t, g))), "Forecast order")
                        duplicates += int(row[5])
                        data.append(list(map(float, row[6:])))
    require(next(rows, None) is None and 0 <= duplicates <= len(HELD) * SLICE, "Records")
    v = np.asarray(data).reshape(len(HELD), len(FITS), len(MODES), len(HORIZONS), G, len(POOL))
    require(np.isfinite(v).all() and v.min() >= 0, "Error values")
    return v, duplicates


def analyze(text):
    v, dup = parse(text)
    k = len(HELD)
    rng = np.random.default_rng(SEED)
    draw = rng.integers(k, size=(N, k))
    weights = np.empty((N, k), dtype=float)
    for i in range(0, N, 500):
        j = draw[i : i + 500].copy() + np.arange(500)[:, None] * k
        weights[i : i + 500] = np.bincount(j.ravel(), minlength=500 * k).reshape(500, k) / k
    out = {}
    for m, tag in enumerate(MODES):
        out[tag] = {}
        for h, t in enumerate(HORIZONS):
            a = v[:, :, m, h]
            y = a.mean(axis=(1, 2))
            pairs = {}
            d = np.stack([y[:, POOL.index(u)] - y[:, POOL.index(w)] for u, w in PAIRS], 1)
            q = np.quantile(weights @ d, [0.025, 0.975, 0.00625, 0.99375], axis=0)
            for j, (u, w) in enumerate(PAIRS):
                r = dict(
                    change=round(float(d[:, j].mean()), 7),
                    groups_positive=int((d[:, j] > 0).sum()),
                    ci=q[:2, j].round(7).tolist(),
                )
                if tag in ("visual", "shear") and t == 9 and j in (0, 2):
                    r["adjusted"] = q[2:, j].round(7).tolist()
                pairs[f"{u}__{w}"] = r
            out[tag][str(t)] = dict(
                means=dict(zip(POOL, y.mean(0).round(7).tolist(), strict=True)),
                by_coefficient=a.mean((0, 1)).round(7).tolist(),
                by_fit=a.mean((0, 2)).round(7).tolist(),
                pairs=pairs,
            )
    return dict(
        groups=k,
        trajectories=k * SLICE,
        duplicate_prefixes=dup,
        forecasts=k * SLICE * (3 * G + 1) * len(MODES) * len(FITS),
        fits=list(FITS),
        order=list(POOL),
        data=out,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--folder", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    f = DOC / "groups.csv"
    path = DOC / "summary.json"
    text = extract(args.folder) if args.folder else f.read_text()
    report = analyze(text)
    if args.write:
        require(args.folder, "Trace location")
        with f.open("x") as stream:
            stream.write(text)
        write(path, report)
    require(text == f.read_text() and report == read(path), "Study outputs")
    for m in MODES:
        print(m, report["data"][m]["9"]["means"])
    for m in ("visual", "shear"):
        for name in ("wrong__own", "start_wrong__start"):
            print(m, name, report["data"][m]["9"]["pairs"][name])
