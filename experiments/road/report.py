"""Verify sealed choices before reading simulator outcomes. Publish log-level sums."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from experiments.transfer.records import read, require, sha, write

from . import cache, reference
from .study import DOC, HOME, KEYS, LOCK, PAIRS, RECEIPT, RUN, SEEDS, check, record

LOGS = DOC / "log-totals.json"
SUMMARY = DOC / "scores.json"
TOL = 1.0e-6


def contrast(a, b, na, nb):
    d = a - b
    better, worse = d > TOL, d < -TOL
    return dict(
        changed=int((na != nb).sum()),
        wins=int(better.sum()),
        losses=int(worse.sum()),
        tied=int((~(better | worse)).sum()),
        up=float(d.clip(min=0.0).sum()),
        down=float(d.clip(max=0.0).sum()),
    )


def totals(y, chosen):
    n = len(y)
    require(
        chosen.shape == (n, len(KEYS)) and (chosen >= 0).all() and (chosen < cache.K).all(),
        "Incomplete choices",
    )
    i = np.arange(n)
    ids = {k: chosen[:, j] for j, k in enumerate(KEYS)}
    scores = {k: y[i, v] for k, v in ids.items()}
    overall = {k: v.sum(0).tolist() for k, v in scores.items()}
    paired = {
        u + "__" + v: contrast(scores[u][:, 0], scores[v][:, 0], ids[u], ids[v]) for u, v in PAIRS
    }
    return dict(
        n=n,
        oracle=float(y[:, :, 0].max(1).sum()),
        mean_option=float(y[:, :, 0].mean(1).sum()),
        sums=overall,
        paired=paired,
    )


def outcomes(root, folder):
    check(folder)
    proof = read(RECEIPT)
    require(proof["registration"] == sha(LOCK), "Changed protocol")
    with np.load(folder / "choices.npz", allow_pickle=False) as f:
        chosen = dict(f)
    with cache.archive(root) as z:
        bank = cache.inputs(z, "test")
        require(proof["digest"] == record(bank, chosen), "Different predictions")
        y = cache.labels(z, bank, held_out=True)
    gids = np.unique(bank.groups, return_inverse=True)[1]
    require(len(np.unique(gids)) == 5, "Unexpected group count")
    results = {}
    for seed in SEEDS:
        a = chosen[str(seed)]
        fixed = len(reference.KEYS) + 1
        require(
            np.array_equal(a[:, :fixed], chosen[str(SEEDS[0])][:, :fixed]), "Fixed method changed"
        )
        results[str(seed)] = [totals(y[gids == g], a[gids == g]) for g in range(5)]
    return dict(
        registration=sha(LOCK), choices=sha(RECEIPT), columns=list(cache.OBSERVED), fits=results
    )


def paired(d, sizes):
    """Exact enumeration of the ordinary cluster bootstrap for five logs."""
    d = np.asarray(d, dtype=float)
    n = np.asarray(sizes, dtype=float)
    require(n.shape == d.shape and 2 <= len(n) <= 5 and (n > 0).all(), "Expected complete clusters")
    idx = np.array(list(itertools.product(range(len(n)), repeat=len(n))))
    draws = 100 * d[idx].sum(1) / n[idx].sum(1)
    return dict(
        change=100.0 * d.sum() / n.sum(),
        interval95=np.quantile(draws, [0.025, 0.975]).tolist(),
        per_log=(100 * d / n).tolist(),
        balanced=100 * (d / n).mean(),
        leave_one_out=(100 * (d.sum() - d) / (n.sum() - n)).tolist(),
        sequences=len(idx),
    )


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    if isinstance(x, (float, np.floating)):
        require(np.isfinite(x), "Nonfinite statistic")
        return round(float(x), 8)
    return x


def summarize(logs):
    sizes = np.array([g["n"] for g in logs])
    n = int(sizes.sum())
    require(len(sizes) == 5 and n == cache.SIZES["test"] and (sizes > 0).all(), "Test size")
    sums = {k: np.asarray([g["sums"][k] for g in logs]) for k in KEYS}
    raw = {}
    for k, a in sums.items():
        require(
            a.shape == (5, len(cache.OBSERVED))
            and (a >= 0).all()
            and (a <= sizes[:, None] + 1e-9).all(),
            "Score bounds",
        )
        raw[k] = dict(zip(cache.OBSERVED, (100.0 * a.sum(0) / n).tolist(), strict=True))
    comparisons = {}
    for u, v in PAIRS:
        key = u + "__" + v
        rows = [g["paired"][key] for g in logs]
        delta = sums[u][:, 0] - sums[v][:, 0]
        for r, size, gain in zip(rows, sizes, delta, strict=True):
            require(
                r["wins"] + r["losses"] + r["tied"] == size
                and r["wins"] + r["losses"] <= r["changed"] <= size
                and r["up"] >= 0
                and r["down"] <= 0
                and abs(r["up"] + r["down"] - gain) < 1e-8,
                "Paired counts",
            )
        item = paired(delta, sizes)
        item.update({k: sum(r[k] for r in rows) for k in ("changed", "wins", "losses", "tied")})
        item["positive_contribution"] = 100 * sum(r["up"] for r in rows) / n
        item["negative_contribution"] = 100 * sum(r["down"] for r in rows) / n
        comparisons[key] = item
    best = 100 * sum(g["oracle"] for g in logs) / n
    require(best + 1.0e-9 >= max(v["score"] for v in raw.values()), "Oracle")
    return rounded(
        dict(
            log_sizes=sizes.tolist(),
            average_option=100 * sum(g["mean_option"] for g in logs) / n,
            oracle=best,
            scores=raw,
            comparisons=comparisons,
        )
    )


def evaluate(data):
    require(
        data["registration"] == sha(LOCK)
        and data["choices"] == sha(RECEIPT)
        and data["columns"] == list(cache.OBSERVED),
        "Protocol",
    )
    require(list(data["fits"]) == list(map(str, SEEDS)), "Fit coverage")
    results = {s: summarize(rows) for s, rows in data["fits"].items()}
    for k in (*reference.KEYS, "center"):
        require(len({r["scores"][k]["score"] for r in results.values()}) == 1, "Control changed")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HOME)
    p.add_argument("--folder", type=Path, default=RUN)
    p.add_argument("--read-labels", action="store_true")
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    check()
    data = outcomes(args.root, args.folder) if args.read_labels else read(LOGS)
    scores = evaluate(data)
    if args.publish:
        require(args.read_labels, "Measured results required")
        write(LOGS, data)
        write(SUMMARY, scores)
    require(read(LOGS) == data and read(SUMMARY) == scores, "Reproduction differs")
    for name, k in scores.items():
        print(name, {m: round(v["score"], 5) for m, v in k["scores"].items()})
