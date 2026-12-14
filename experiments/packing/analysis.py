"""Summarize the count-transfer study and cross-check all per-block replay receipts."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math

import numpy as np

from . import protocol as p
from . import reference, trial

DRAWS = 20000
SEED = 1136
SIZES = {"fiber": 199032, "legacy": 199032, "affine": 100, "linear": 16, "state": 199032}


def weight(method):
    filename = {"state": "state_grip_0.pt", "affine": "palm_affine.npz"}.get(method, "grip_0.pt")
    return json.loads(reference.DIR.joinpath("../artifacts/multi-models.json").read_text())[
        "files"
    ]["models/" + filename]["sha256"]


def save(path, text, write):
    if not isinstance(text, str):
        text = json.dumps(text, indent=2, allow_nan=False) + "\n"
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    p.check(path.read_text() == text, "Outdated table " + str(path))


def csv_text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def uncertainty(values, per_task, seed=SEED):
    """Paired observations resampled within each task at its original weight."""
    raw = np.asarray(values, dtype=np.float64)
    p.check(raw.ndim == 1 and len(raw) % per_task == 0 and np.isfinite(raw).all(), "Wrong grouping")
    x = raw.reshape(-1, per_task)
    rng = np.random.default_rng(seed)
    draws = []
    for lo in range(0, DRAWS, 500):
        ids = rng.integers(per_task, size=(min(500, DRAWS - lo), *x.shape))
        samples = x[np.arange(len(x))[None, :, None], ids].mean((1, 2))
        draws.append(samples)
    return dict(
        mean=float(raw.mean()),
        ci95=np.quantile(np.concatenate(draws), [0.025, 0.975]).round(7).tolist(),
    )


def ceiling(count):
    """One-sided 95% lower bound conditional on independent draws, only for zero failures."""
    p.check(isinstance(count, int) and count > 0, "No trials")
    return round(math.exp(math.log(0.05) / count), 8)


def read(n, m):
    rows = []
    starts = []
    receipts = []
    h = weight(m)
    for t in range(1, 6):
        for g in p.GROUPS:
            args = (m, n, g, t, "evaluation")
            d, r = trial.read(args)
            p.check(
                r["weight"] == h
                and r["size"] == SIZES[m]
                and r["torch"].split("+", 1)[0] == "2.8.0",
                "Control change",
            )
            path, receipt, audit = trial.files(*args)
            record = json.loads(audit.read_text())
            expected = dict(
                end=p.key(d["end"]),
                actions=p.key(d["actions"]),
                steps=int(d["length"].sum()),
                solved=int(d["solved"].sum()),
                receipt=p.digest(receipt),
            )
            p.check(record == expected, "Inconsistent replay")
            receipts.append(p.digest(audit))
            starts += r["starts"]
            moves = trial.split_arrays(d, "moves", "n_moves")
            selection = trial.split_arrays(d, "selection", "length")
            for j in range(10):
                p.check(len(selection[j]) == d["length"][j], "Invalid stream length")
                rows.append(
                    dict(
                        method=m,
                        cubes=n,
                        task=t,
                        group=g,
                        index=j,
                        reset=int(d["seed"][j]),
                        start=r["starts"][j],
                        solved=int(d["solved"][j]),
                        commands=int(d["length"][j]),
                        misses=int(d["misses"][j]),
                        moves=len(moves[j]),
                        buffers=int(moves[j][:, 2].sum()),
                        final_phase=trial.STAGES[selection[j][-1, 0]],
                    )
                )
    p.check(len(set(starts)) == len(rows) == 400 and len(set(receipts)) == 40, "Missing starts")
    return rows, starts, receipts


def block(rows):
    d = {
        k: np.asarray([v[k] for v in rows])
        for k in ("solved", "commands", "misses", "buffers", "moves")
    }
    r = dict(
        episodes=len(rows),
        solved=int(d["solved"].sum()),
        rate=float(d["solved"].mean()),
        mean_commands=float(d["commands"].mean()),
        total_commands=int(d["commands"].sum()),
        max_commands=int(d["commands"].max()),
        misses=int(d["misses"].sum()),
        moves=int(d["moves"].sum()),
        buffers=int(d["buffers"].sum()),
    )
    if r["solved"] == len(rows):
        r["one_sided_lower"] = ceiling(len(rows))
    return r


def contrast(a, b):
    p.check([x["start"] for x in a] == [x["start"] for x in b], "Unpaired outcomes")

    def diff(k):
        return np.asarray([x[k] - y[k] for x, y in zip(a, b, strict=True)])

    gain = diff("solved")
    saved = -diff("commands")
    return dict(
        success_points=uncertainty(100 * gain, 80),
        saved=uncertainty(saved, 80),
        only_fiber=int((gain > 0).sum()),
        only_control=int((gain < 0).sum()),
        faster=int((saved > 0).sum()),
        slower=int((saved < 0).sum()),
        tied=int((saved == 0).sum()),
    )


def report(n, write=False):
    src = reference.run()[str(n)]
    summary = dict(
        design=trial.verify(),
        cubes=n,
        limit=p.CAP[n],
        reference=src["file"],
        draws=DRAWS,
        seed=SEED,
        models={},
        vs={},
    )
    panels = {}
    records = []
    for m in trial.METHODS:
        rows, starts, receipts = read(n, m)
        records.extend(rows)
        restricted = rows[80:]
        panels[m] = rows
        summary["models"][m] = dict(
            all=block(rows),
            tasks2to5=block(restricted),
            by_task=[block(rows[80 * t : 80 * (t + 1)]) for t in range(5)],
            by_group=[block([v for v in rows if v["group"] == g]) for g in p.GROUPS],
            by_limit={
                str(x): sum(r["solved"] and r["commands"] <= x for r in rows)
                for x in (500, 750, 1000, 1250, 1500, 2000, 2500, 3000)
                if x <= p.CAP[n]
            },
            weight=weight(m),
            parameters=SIZES[m],
            replays=receipts,
        )
        if m != "fiber":
            summary["vs"][m] = dict(
                all=contrast(panels["fiber"], rows),
                tasks2to5=contrast(panels["fiber"][80:], restricted),
            )
        stats = summary["models"][m]["all"]
        print(n, m, stats["solved"], stats["mean_commands"], stats["misses"], flush=True)
    path = reference.DIR / f"cube{n}"
    save(path.with_suffix(".json"), summary, write)
    save(path.with_suffix(".csv"), csv_text(records), write)
    return summary


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("sizes", type=int, nargs="+", choices=p.CAP)
    a.add_argument("--write", action="store_true")
    args = a.parse_args()
    for n in args.sizes:
        report(n, args.write)
