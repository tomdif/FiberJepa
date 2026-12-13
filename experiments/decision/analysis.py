"""Paired analysis on anonymous outcome patterns. Opening labels is a separate command."""

from __future__ import annotations

import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from experiments.transfer.records import read, require, sha, write

from .fit import development, folds, measure
from .source import BASE, HOME, archive, dataset, digest, fitting, load
from .study import BASIS, BOOT, CV, DOC, DRAWS, FAMILY, LOCK, PRIMARY, RUN, SECONDARY, TAGS, verify


def cv_summary(root, files):
    import torch

    x, y = development(root)
    outcomes = {}
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            for key in d.files:
                z = torch.from_numpy(d[key])
                require(z.shape == y.shape and torch.isfinite(z).all(), "CV matrix")
                picked = measure(z, y)
                entry = dict(
                    hits=picked[0],
                    available_in_top_three=picked[1],
                    by_fold=[measure(z[k], y[k])[0] for k in folds()],
                )
                if key in outcomes:
                    require(outcomes[key] == entry, "Different CV baseline")
                outcomes[key] = entry
    require(
        set(outcomes) == set(TAGS) - {"d_jepa", "lewm", "tdjepa", "neighbors"},
        "Incomplete cross-fit",
    )
    return dict(
        fit=len(y),
        successes=int(y.sum()),
        n=int(y.numel()),
        all_good=int(y.all(1).sum()),
        some_good=int(y.any(1).sum()),
        sources=digest(x["episode_ids"]),
        scores=dict(sorted(outcomes.items())),
    )


def selected(ids, positions, labels):
    # Resolve the chosen IDs, not positions within the 63 retained options.
    match = ids[:, None, :] == positions[:, :, None]
    require((match.sum(-1) == 1).all(), "Unknown ID")
    return np.take_along_axis(labels, match.argmax(-1), axis=1)


def collect(root, folder, group):
    verify(folder)
    receipt = read(folder / (group + ".json"))
    require(receipt["registration"] == sha(LOCK), "Wrong registration")
    with np.load(folder / (group + ".npz"), allow_pickle=False) as arrays:
        chosen = dict(arrays)
    require({k: digest(v) for k, v in chosen.items()} == receipt["selected"], "Changed selection")
    with dataset(root) as a:
        train = load(a, "train")
        if group == "confirmation":
            q = load(a, "independent_256")
            y = archive(a, f"{BASE}/independent_256/labels.npz", ["success"])["success"]
            for k in ("episode_ids", "start_ids"):
                require(not np.intersect1d(q[k], train[k]).size, "Population overlap")
        elif group == "calibration":
            _, label, m = fitting(a)
            q = {k: v[m] for k, v in train.items()}
            y = label[m]
        else:
            raise ValueError(group)
    ids = q["candidate_ids"]
    require(ids.shape == y.shape and np.isin(y, [0, 1]).all(), "Outcomes")
    require(
        np.array_equal(chosen["sources"], q["episode_ids"])
        and np.array_equal(chosen["starts"], q["start_ids"]),
        "Pairing",
    )
    require(len(y) == len(set(q["episode_ids"])), "Expected distinct episodes")
    by_seed = {}
    for seed in BASIS:
        p = chosen[str(seed)]
        hits = selected(ids, p, y)
        require(hits.shape == (len(y), len(TAGS)), "Outcomes")
        counts = Counter("".join(map(str, row)) for row in hits.astype(int))
        by_seed[str(seed)] = dict(sorted(counts.items()))
    return dict(
        group=group,
        receipt=receipt,
        options=ids.shape[1],
        n=len(y),
        best=int(y.any(-1).sum()),
        all_good=int(y.all(-1).sum()),
        total_good=int(y.sum()),
        order=list(TAGS),
        patterns=by_seed,
    )


def matrix(record, seed):
    p = record["patterns"][str(seed)]
    require(
        tuple(record["order"]) == TAGS
        and all(
            set(k) <= {"0", "1"} and len(k) == len(TAGS) and isinstance(n, int) and n > 0
            for k, n in p.items()
        ),
        "Anonymous patterns",
    )
    y = np.concatenate([np.tile([int(b) for b in k], (n, 1)) for k, n in sorted(p.items())])
    require(y.shape == (record["n"], len(TAGS)), "Group count")
    return y


def binomial(w, l):
    n = w + l
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / (2**n))


def summarize(y, boot=DRAWS):
    n = len(y)
    table = {
        tag: dict(n=n, hits=int(v.sum()), pct=round(100.0 * float(v.mean()), 5))
        for tag, v in zip(TAGS, y.T, strict=True)
    }
    pairs = (*PRIMARY, *SECONDARY)
    obs = []
    compare = {}
    for a, b in pairs:
        change = y[:, TAGS.index(a)] - y[:, TAGS.index(b)]
        wins, losses = int((change == 1).sum()), int((change == -1).sum())
        row = dict(
            pp=round(100.0 * float(change.mean()), 6),
            wins=wins,
            losses=losses,
            ties=n - wins - losses,
            paired_exact_p=round(binomial(wins, losses), 9),
        )
        compare[a + "__" + b] = row
        obs.append(change)
    observed = np.stack(obs, 1)
    draws = np.empty((boot, len(pairs)), dtype=float)
    rng = np.random.default_rng(BOOT)
    for j in range(0, boot, 1024):
        b = min(boot - j, 1024)
        # Resample entire anonymous rows jointly, preserving all methods.
        chosen = rng.integers(n, size=(b, n))
        draws[j : j + b] = observed[chosen].sum(1) * 100.0 / n
    passed = []
    for k, pair in enumerate(pairs):
        label = "__".join(pair)
        row = compare[label]

        def interval(level, index):
            q = (1.0 - level) / 2.0
            return np.quantile(draws[:, index], [q, 1.0 - q]).round(6).tolist()

        row["interval95"] = interval(0.95, k)
        if pair in PRIMARY:
            ci = interval(FAMILY, k)
            row["family_interval"] = ci
            passed.append(ci[0] > 0 and (k != 0 or row["pp"] >= 3.0))
    return dict(scores=table, comparisons=compare, passes_both=all(passed))


def compute(record, details=True):
    require(
        record["options"] == 63
        and record["n"] == {"calibration": 64, "confirmation": 256}[record["group"]],
        "Population",
    )
    require(record["receipt"]["registration"] == sha(LOCK), "Registration")
    scores = {}
    for seed in BASIS:
        y = matrix(record, seed)
        require(
            (y.sum(0) <= record["best"]).all() and (y.sum(0) >= record["all_good"]).all(),
            "Feasibility",
        )
        scores[str(seed)] = {tag: int(column.sum()) for tag, column in zip(TAGS, y.T, strict=True)}
    primary = matrix(record, BASIS[0])
    summary = summarize(primary) if details else {}
    return dict(n=record["n"], seed=BASIS[0], by_fit=scores, **summary)


def run(group, root, folder, out):
    source = DOC / (group + "-counts.json")
    dest = DOC / (group + ".json")
    data = collect(root, folder, group) if root else read(source)
    report = compute(data, group == "confirmation")
    if out:
        require(root, "Expected predictions")
        out.mkdir(exist_ok=True, parents=True)
        write(out / source.name, data)
        write(out / dest.name, report)
    else:
        require(data == read(source) and report == read(dest), "Different decisions")
    print(group, report["n"], report["by_fit"][str(BASIS[0])])
    if group == "confirmation":
        for u, v in PRIMARY:
            print(u, v, report["comparisons"][u + "__" + v])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path)
    cli.add_argument("--folder", type=Path, default=RUN)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--crossfit", type=Path, nargs="+")
    args = cli.parse_args()
    if args.crossfit:
        result = cv_summary(args.root or HOME, args.crossfit)
        if args.out:
            write(args.out / CV.name, result)
        else:
            require(result == read(CV), "Different training results")
    else:
        verify(args.folder)
        for g in ("calibration", "confirmation"):
            run(g, args.root, args.folder, args.out)
