"""Rank a released set of 492,288 paths and measure angular forecast error."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np
import torch

from fiber import placement
from fiber.shared.interface import images

from . import candidates as bank
from .challenge import digest
from .rollout_bench import HOME, TRIALS, make_agent, source
from .transcript import FITS, ROOT, check, emit, inventory, sha
from .transfer import setup
from .turn_return import GOAL, GROUPS, Arcs, read_cases

OUT = ROOT / "rollout-ranks"
LEDGER = HOME / "ranking.csv"
REPORT = HOME / "ranking.json"
HEAD = "fit model index group slot first best angular_mae".split()
TOP = (1, 4, 16, 641)


def angle(pred, goal):
    x, y = pred[..., 4:6], goal[..., 4:6]
    cross = x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
    return torch.rad2deg(torch.atan2(cross.abs(), (x * y).sum(-1)))


def relative(s, k, i):
    return Path(k) / str(s) / f"{i:02d}.npz"


def evidence(path, manifest):
    check(digest(path) == manifest[str(path)]["sha256"], "Original bank changed")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


@torch.inference_mode()
def run(seeds, models, dest):
    setup()
    db = Arcs("practice")
    manifest = inventory("unified-options")
    for s in seeds:
        for k in models:
            actor = make_agent(k, s, 5)
            for i in range(bank.N // bank.BATCH):
                p = bank.OUT / bank.filename(s, i) / "plans.npz"
                u = evidence(p, manifest)["commands"]
                rows = db.rows[i * bank.BATCH : (i + 1) * bank.BATCH]
                now, goal = [
                    torch.from_numpy(images(db.frames(rows + offset))) for offset in (0, GOAL)
                ]
                view = actor.lens.read(now, goal)
                padded = torch.nn.functional.pad(torch.from_numpy(u), (0, 3))
                h = torch.zeros(bank.BATCH, 5, 5)
                traj = placement.predicted(actor.lens.local, view, h, padded)
                cost = placement.cost(view, traj, actor.rule.keep_angle, actor.preference)
                err = angle(traj[:, :, -1], view.goal[:, None])
                check(torch.isfinite(cost + err).all(), "Forecast")
                data = dict(
                    score=cost.numpy(),
                    angle=err.numpy(),
                    proposals=np.frombuffer(bytes.fromhex(digest(p)), np.uint8),
                    weights=np.frombuffer(bytes.fromhex(actor.meta["ckpt"]), np.uint8),
                )
                bank.save(dest / relative(s, k, i), data)
            print(s, k, bank.N * bank.WIDTH, flush=True)


def records(values, actual):
    cost, theta = values["score"], values["angle"]
    hits = actual["first"]
    check(hits.shape == cost.shape == theta.shape == (bank.BATCH, bank.WIDTH), "Prediction shape")
    check(
        np.isfinite(cost + theta).all() and theta.min() >= 0 and theta.max() <= 180.0001, "Scores"
    )
    check(hits.min() >= 0 and hits.max() <= bank.MOVES, "First hit")
    for j, order in enumerate(np.argsort(cost, axis=1, kind="stable")):
        rank = np.flatnonzero(hits[j, order])
        delta = np.mean(np.abs(theta[j].astype(float) - actual["last"][j, :, 2]))
        yield (
            int(order[0]) + 1,
            int(hits[j, order[0]]),
            int(rank[0]) + 1 if len(rank) else 0,
            f"{delta:.8f}",
        )


def extract(raw):
    cache = inventory("unified-ranks")
    original = inventory("unified-options")
    models = inventory("unified-hindsight") | inventory("unified-rollout-models")
    seen = set()
    body = io.StringIO()
    writer = csv.writer(body, lineterminator="\n")
    writer.writerow(HEAD)
    cases, _ = read_cases("practice")
    for s in FITS:
        for k in TRIALS:
            for i in range(bank.N // bank.BATCH):
                rel = relative(s, k, i)
                old = bank.OUT / bank.filename(s, i)
                actual = evidence(old / "actual.npz", original)
                check(digest(raw / rel) == cache[str(OUT / rel)]["sha256"], "Prediction file")
                seen.add(str(OUT / rel))
                with np.load(raw / rel, allow_pickle=False) as f:
                    values = dict(f)
                check(
                    values["proposals"].tobytes().hex()
                    == original[str(old / "plans.npz")]["sha256"],
                    "Choices",
                )
                check(
                    values["weights"].tobytes().hex() == models[str(source(k, s))]["sha256"], "Fit"
                )
                for j, r in enumerate(records(values, actual), i * bank.BATCH):
                    writer.writerow([s, k, j, cases[j]["kind"], *r])
    check(seen == set(cache), "Files")
    return body.getvalue()


def analyze(text):
    data = csv.reader(io.StringIO(text))
    check(next(data) == HEAD, "Columns")
    table = {k: [] for k in TRIALS}
    cases, _ = read_cases("practice")
    for s in FITS:
        for k in TRIALS:
            for i, r in enumerate(cases):
                row = next(data)
                check(row[:4] == [str(s), k, str(i), r["kind"]], "Order")
                win, f, best = map(int, row[4:7])
                err = float(row[7])
                check(
                    0 < win <= 641
                    and 0 <= best <= 641
                    and (best == 1) == bool(f)
                    and 0 <= f <= 25
                    and 0 <= err <= 180,
                    "Rank",
                )
                table[k].append((best, err))
    check(next(data, None) is None, "Missing or additional score")
    out = {}
    prev = np.asarray(table["ordinary"])[:, 0]
    for k, items in table.items():
        ranks, errors = np.asarray(items).T
        check(np.array_equal(prev == 0, ranks == 0) and (ranks > 0).sum() == 516, "Changing oracle")
        output = {}
        by_group = np.tile([r["kind"] for r in cases], len(FITS))
        for group in ("all", *GROUPS):
            ids = by_group == group if group != "all" else np.ones(len(ranks), bool)
            t = ranks[ids]
            ref = prev[ids]
            output[group] = dict(
                searches=len(t),
                top={str(n): int(np.sum((t > 0) & (t <= n))) for n in TOP},
                wins=int(np.sum((t == 1) & (ref != 1))),
                losses=int(np.sum((t != 1) & (ref == 1))),
                angular_mae=round(float(errors[ids].mean()), 7),
            )
        out[k] = output
    return dict(ledger=sha(text.encode()), choices=bank.N * bank.WIDTH * len(FITS), models=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("predict", "report"))
    p.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--models", nargs="+", choices=tuple(TRIALS), default=tuple(TRIALS))
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.mode == "predict":
        run(a.seeds, a.models, a.raw or OUT)
    else:
        check(not a.write or a.raw is not None, "All scores required")
        text = extract(a.raw) if a.raw else LEDGER.read_text()
        result = analyze(text)
        emit(LEDGER, text, a.write)
        emit(REPORT, result, a.write)
        print(result["choices"], {k: v["all"] for k, v in result["models"].items()})
