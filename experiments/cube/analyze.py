"""Summarize the single-cube controls. Optionally audit both archives."""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.transfer.records import read, require, sha

from .actions import DEST, METHODS, PANEL, SEEDS, SIZES, hash_actions, stem

ROOT = Path("benchmarks/cube")
HEADER = "split draw seed arm row episode start hit digest_match mae mse first_mae".split()
TESTS = (("fiber", "unprojected"), ("unprojected", "aligned"), ("aligned", "inverse"))


def manifest(name):
    return read(Path("benchmarks/artifacts") / (name + ".json"))["files"]


def combinations():
    for split, draws in PANEL.items():
        for draw, seed, arm in itertools.product(draws, SEEDS, METHODS):
            yield split, draw, seed, arm


def extract(runs, plans, db=None):
    runs_id = manifest("cube-runs")
    plans_id = manifest("cube-commands")
    models = {**manifest("standard-models"), **manifest("cube-controls")}
    require(len(plans_id) == 72, "Plan count")
    stream = io.StringIO()
    write = csv.writer(stream, lineterminator="\n").writerow
    write(HEADER)
    identities = {}
    for split, draw, seed, arm in combinations():
        name = stem(arm, seed, split, draw)
        n = SIZES[split]
        family, iters = METHODS[arm]
        f = runs / (name + ".json")
        g = plans / (name + ".npz")
        require(sha(f) == runs_id[f"results/cube/{f.name}"]["sha256"], name)
        require(sha(g) == plans_id[f"results/cube-commands/{g.name}"]["sha256"], name)
        raw = read(f)
        ckpt = models[f"models/{family}_cube_{seed}.pt"]["sha256"]
        expected = dict(
            task="cube",
            split=split,
            eval_seed=draw,
            n=n,
            offset=25,
            commit=25,
            budget=50,
            batch=5,
            reuse=False,
            history=True,
            policy=dict(
                model="NeuralFiber",
                device="cuda",
                steps=5,
                seed=seed,
                parameters=2655791,
                iters=iters,
                projection=0.6,
                ckpt=ckpt,
            ),
        )
        require(all(raw[k] == v for k, v in expected.items()), name)
        with np.load(g, allow_pickle=False) as archive:
            x = dict(archive)
        dims = dict(
            rows=(),
            proposed=(25, 5),
            executed=(50, 5),
            mae=(5,),
            mse=(5,),
            first_abs=(5,),
            expert_sha256=(),
        )
        require(set(x) == set(dims), name)
        for k, v in dims.items():
            a = x[k]
            require(a.shape == (n, *v), name)
            if k != "expert_sha256":
                require(np.isfinite(a).all(), name)
        preds, actions = x["proposed"], x["executed"]
        require(np.max(np.abs(preds)) <= 1 and np.max(np.abs(actions)) <= 1, "Command range")
        require(len(raw["outcomes"]) == n, "Grade count")
        digest = (x["rows"].tobytes(), x["expert_sha256"].tobytes())
        require(identities.setdefault((split, draw), digest) == digest, "Unpaired targets")
        if db is not None:
            ids = db.episodes.sample(split, None, draw, 25)
            require(np.array_equal(x["rows"], ids), "Wrong sampled rows")
            require(not np.isin(db.episodes.ep[ids], db.episodes.train).any(), "Fit overlap")
            gt = db.act[ids[:, None] + np.arange(25)]
            require(
                np.array_equal([hash_actions(v).encode() for v in gt], x["expert_sha256"]),
                "Expert change",
            )
            err = preds.astype(float) - gt
            for k, arr in (
                ("first_abs", np.abs(err[:, 0])),
                ("mae", np.abs(err).mean(1)),
                ("mse", (err**2).mean(1)),
            ):
                require(np.allclose(arr, x[k], atol=1e-12, rtol=0), "Different error")
        for j, o in enumerate(raw["outcomes"]):
            row, hit = o["row"], o["first_hit"]
            end = hit or 50
            require(o["success"] == (hit > 0) and row == x["rows"][j], "Wrong result")
            m = min(end, 25)
            require(np.array_equal(actions[j, :m], preds[j, :m]), "Different prefix")
            require(not actions[j, end:].any(), "Nonzero padding")
            same = hash_actions(actions[j]) == o["actions_sha256"]
            require(same or end > 25, "First block disagrees")
            write(
                [
                    split,
                    draw,
                    seed,
                    arm,
                    row,
                    o["episode"],
                    o["start"],
                    hit,
                    int(same),
                    *(f"{x[k][j].mean():.12f}" for k in ("mae", "mse", "first_abs")),
                ]
            )
    return stream.getvalue()


def unpack(body):
    rows = csv.reader(io.StringIO(body))
    require(next(rows) == HEADER, "Column order")
    grouped = {s: [] for s in PANEL}
    episodes = {}
    for split, draw, seed, arm in combinations():
        r = list(itertools.islice(rows, SIZES[split]))
        require(
            len(r) == SIZES[split]
            and all(
                t[:4] == [split, str(draw), str(seed), arm] and len(t) == len(HEADER) for t in r
            ),
            "Unexpected panel",
        )
        v = np.array([t[4:] for t in r], dtype=float)
        require(
            np.isfinite(v).all() and (v >= 0).all() and (v[:, :5] == np.floor(v[:, :5])).all(),
            "Invalid trial",
        )
        require(
            (v[:, 0] == v[:, 1] * 201 + v[:, 2]).all() and (v[:, 2] <= 175).all(), "Source offsets"
        )
        require((v[:, 3] <= 50).all() and (v[:, 4] <= 1).all(), "Outcome range")
        require(
            ((v[:, 3] == 0) | (v[:, 3] > 25) | (v[:, 4] == 1)).all(),
            "Digest mismatch before replan",
        )
        require((v[:, 5] ** 2 <= v[:, 6] + 1e-10).all(), "Squared error bound")
        identity = v[:, :3].astype(int)
        require(np.array_equal(episodes.setdefault((split, draw), identity), identity), "Identity")
        grouped[split].append(v)
    require(next(rows, None) is None, "Extra trials")
    blocks = {}
    for split, values in grouped.items():
        # [draw, fit, method, start, field] -> [method, fit, draw * start, field]
        v = np.stack(values).reshape(len(PANEL[split]), len(SEEDS), len(METHODS), SIZES[split], -1)
        blocks[split] = v.transpose(2, 1, 0, 3, 4).reshape(
            len(METHODS), len(SEEDS), -1, v.shape[-1]
        )
    ep = {k: set(b[0, 0, :, 1].astype(int)) for k, b in blocks.items()}
    for k in ("test", "audit"):
        require(
            len(ep[k]) == SIZES[k]
            and all(ep[k].isdisjoint(v) for key, v in ep.items() if k != key),
            "Episode overlap",
        )
    return blocks


def measures(values):
    h = values[..., 3]
    return dict(
        attempts=h.size,
        solved=int((h > 0).sum()),
        by_25=int(((h > 0) & (h <= 25)).sum()),
        mean_commands=round(float(np.where(h, h, 50).mean()), 6),
        maes_by_fit=np.round(values[..., 5].mean(1), 8).tolist(),
        mae=round(float(values[..., 5].mean()), 8),
        rmse=round(float(values[..., 6].mean() ** 0.5), 8),
        first_mae=round(float(values[..., 7].mean()), 8),
        same_digest=int(values[..., 4].sum()),
    )


def boot(data):
    # Exploratory intervals on the reserved starts. Pair all variants and
    # retain all three fitted models for every sampled source episode.
    d = np.stack(
        [
            data[list(METHODS).index(a), ..., 5] - data[list(METHODS).index(b), ..., 5]
            for a, b in TESTS
        ]
    )
    mean = d.mean(1)
    rng = np.random.default_rng(817963)
    sampled = np.concatenate(
        [
            mean[:, rng.integers(mean.shape[1], size=(250, mean.shape[1]))].mean(-1)
            for _ in range(80)
        ],
        axis=1,
    )
    return [
        dict(
            left=a,
            right=b,
            difference=round(float(mean[i].mean()), 8),
            interval=np.quantile(sampled[i], [0.025, 0.975]).round(8).tolist(),
        )
        for i, (a, b) in enumerate(TESTS)
    ]


def report(body):
    blocks = unpack(body)
    panels = {}
    for name, x in blocks.items():
        panels[name] = dict(
            starts=x.shape[2],
            distinct_episodes=len(np.unique(x[..., 1])),
            arms={arm: measures(v) for arm, v in zip(METHODS, x, strict=True)},
        )
    diffs = []
    for split, x in blocks.items():
        for a, k, j in np.argwhere(x[..., 4] == 0):
            row, ep, start, hit = x[a, k, j, :4].astype(int).tolist()
            diffs.append(
                dict(
                    split=split,
                    seed=SEEDS[k],
                    arm=list(METHODS)[a],
                    row=row,
                    episode=ep,
                    start=start,
                    hit=hit,
                )
            )
    return dict(
        seeds=list(SEEDS),
        panels=panels,
        regenerated_hash_differences=diffs,
        descriptive_audit_mae=boot(blocks["audit"]),
    )


def main(args):
    root = args.out or ROOT
    table = root / "trials.csv"
    summary = root / "summary.json"
    require(not (args.out or args.expert) or args.archives, "Raw archives required")
    if args.expert:
        from fiber.data import Archive

        with Archive("cube") as db:
            body = extract(args.runs, args.plans, db)
    elif args.archives:
        body = extract(args.runs, args.plans)
    else:
        body = table.read_text()
    data = report(body)
    result = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if args.out:
        root.mkdir(exist_ok=True, parents=True)
        require(not (table.exists() or summary.exists()), "Use a new output directory")
        for dest, text in ((table, body), (summary, result)):
            with dest.open("x", newline="") as f:
                f.write(text)
    else:
        require(
            table.read_text() == body and summary.read_text() == result,
            "Different cube summary or trials",
        )
    print(
        "Verified",
        sum(v["attempts"] for p in data["panels"].values() for v in p["arms"].values()),
        "plans",
    )
    for arm, v in data["panels"]["audit"]["arms"].items():
        print(arm, v["solved"], v["mae"], v["same_digest"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("results/cube"))
    p.add_argument("--plans", type=Path, default=DEST)
    p.add_argument("--archives", action="store_true")
    p.add_argument(
        "--expert", action="store_true", help="Also regenerate target errors from the source data"
    )
    p.add_argument("--out", type=Path)
    main(p.parse_args())
