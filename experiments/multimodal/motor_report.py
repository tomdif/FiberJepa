"""Recalculate per-window and paired estimates from the published motor ledgers."""

from __future__ import annotations

import argparse

import numpy as np

from . import audit, tables
from . import motor_data as bank
from . import motor_evaluate as ev
from . import motor_lock as lock
from .download import digest
from .robot_data import ensure

DRAWS = 20000
SEED = 743817
OUT = lock.PAPER / "scores" / "motor"
GROUPS = {
    k: [ev.MODELS.index(f"response_{k}_s{s}") for s in lock.SEEDS]
    for k in ("joint", "numeric", "physical")
}
GROUPS.update(hold=[0], parent=[1])


def read(name, split, view):
    dest = ev.file(name, split, view)
    h = audit.record(dest.with_suffix(".json"))
    source = "test" if split == "pairs" else split
    std = h["std"]
    ensure(
        min(std) > 0
        and h
        == dict(
            ev.metadata(name, split, view, audit.pack_hash(name, source), {"state": [None, std]}),
            ledger=digest(dest),
        ),
        "Alignment",
    )
    d = audit.arrays(dest)
    r = d["row"]
    n = len(r)
    ensure(
        n == (8192 if split in ("pairs", "new_surface") else 4096)
        and (np.diff(r) > 0).all()
        and (r >= bank.PAST).all(),
        "Rows",
    )
    ensure(
        d["episode"].shape == (n,)
        and d["squared"].shape == (len(ev.MODELS), n, len(std))
        and (d["squared"] >= 0).all(),
        "Ledger shape",
    )
    channels = np.ones(len(std), bool)
    if view == "sparse":
        channels[5] = False
    np.testing.assert_array_equal(channels, d["channels"])
    if not channels.all():
        ensure(not d["squared"][:, :, ~channels].any(), "Masked output")
    if view in ("camera", "swapped"):
        expected = r if view == "camera" else r[ev.scramble(d["episode"])]
        np.testing.assert_array_equal(d["frame_row"], expected)
    if name == "shear":
        c = d["cart"]
        ensure(c.shape == (len(ev.MODELS) + 1, n), "Cart shape")
        np.testing.assert_allclose(
            (c[:-1] - c[-1]) ** 2, d["squared"][:, :, 2], rtol=1e-6, atol=1e-7
        )
        if split in ("pairs", "new_surface"):
            np.testing.assert_array_equal(d["episode"], np.arange(n))
            np.testing.assert_array_equal(r, np.arange(n) * 11 + 2)
            # Both paths have the same observations and sum. A mean-only
            # predictor must give the same cart forecast to A and B.
            mean = ev.MODELS.index("response_mean_s0")
            np.testing.assert_array_equal(c[mean, ::2], c[mean, 1::2])
    d["units"] = d["episode"] // 2 if name == "shear" else d["episode"]
    return h, d


def group(values):
    return {k: np.asarray(values[ids]).mean(0) for k, ids in GROUPS.items()}


def summary(name, split, h, d):
    sq = d["squared"].astype(float)
    visible = d["channels"]
    errors = sq[:, :, visible].mean(-1)
    raw = np.sqrt(errors.mean(1))
    metrics = dict(rmse=raw)
    if name in ("cube", "cria"):
        metrics["translation_mm"] = (
            np.sqrt((sq[:, :, :3] * np.square(h["std"][:3])).sum(2)).mean(1) * 1000
        )
    if name == "shear":
        metrics["cart_rmse_mm"] = np.sqrt(sq[:, :, 2].mean(1)) * h["std"][2] * 1000
        if split in ("pairs", "new_surface"):
            delta = np.diff(d["cart"].astype(float).reshape(len(ev.MODELS) + 1, -1, 2), axis=-1)[
                :, :, 0
            ]
            v = delta[-1] * delta[:-1]
            metrics["order_pct"] = 100 * ((v > 0) + 0.5 * (v == 0)).mean(1)
    rows = []
    for i, label in enumerate(ev.MODELS):
        rows.append(
            dict(
                source=name,
                split=split,
                view=h["view"],
                model=label,
                n=len(d["row"]),
                clusters=len(np.unique(d["units"])),
                **{k: round(float(v[i]), 9) for k, v in metrics.items()},
            )
        )
    fields = {k: {m: round(float(x), 10) for m, x in group(v).items()} for k, v in metrics.items()}
    return rows, fields, errors


def sample(data, unit, seed=SEED, draws=DRAWS, *, root=True):
    """Return the root mean or mean per model with the original window weighting inside each resample."""
    ids, j = np.unique(unit, return_inverse=True)
    n = len(ids)
    counts = np.bincount(j)
    by = np.stack([np.bincount(j, weights=row) for row in data], axis=0)
    g = np.random.default_rng(seed)
    out = []
    for i in range(0, draws, 256):
        length = min(256, draws - i)
        idx = g.integers(0, n, size=(length, n))
        weight = (
            np.bincount((idx + np.arange(length)[:, None] * n).ravel(), minlength=n * length)
            .reshape(length, n)
            .T.astype(float)
        )
        v = (by @ weight) / (counts @ weight)
        out.append(np.sqrt(v) if root else v)
    return np.concatenate(out, axis=1)


def interval(point, bootstrap):
    return dict(
        mean=round(float(point), 8), ci95=np.quantile(bootstrap, [0.025, 0.975]).round(8).tolist()
    )


def contrast(x, y):
    return {k: 100 * (1 - x["joint"] / x[k]) for k in y}


def primary(errors, units, index):
    point = np.sqrt(errors.mean(1))
    order = ["joint", "numeric", "physical", "parent"]
    ids = sum((GROUPS[k] for k in order), [])
    means = group(point)
    draws = sample(errors[ids], units, seed=SEED + index)
    boot = {k: draws[[ids.index(i) for i in GROUPS[k]]].mean(0) for k in order}
    mean = contrast(means, order[1:])
    ens = contrast(boot, order[1:])
    return {k: interval(mean[k], ens[k]) for k in mean}, ens


def order_intervals(d, index):
    gap = np.diff(d["cart"].astype(float).reshape(len(ev.MODELS) + 1, -1, 2), axis=-1)[:, :, 0]
    product = gap[-1] * gap[:-1]
    score = ((product > 0) + 0.5 * (product == 0)) * 100
    data = group(score)
    data["mean_s0"] = score[ev.MODELS.index("response_mean_s0")]
    data["joint_s0"] = score[ev.MODELS.index("response_joint_s0")]
    delta = {k: data["joint"] - data[k] for k in ("parent", "numeric", "physical")}
    delta["mean_s0"] = data["joint_s0"] - data["mean_s0"]
    a = np.stack(list(delta.values()))
    b = sample(a, np.arange(a.shape[-1]), SEED + index, root=False)
    return {k: interval(delta[k].mean(), v) for k, v in zip(delta, b, strict=True)}


def panel(name, split, index):
    by, rows, info = {}, {}, {}
    ledger = []
    for view in ev.views(name, split):
        h, d = read(name, split, view)
        if view != "observed":
            base = rows["observed"]
            for k in ("row", "episode"):
                np.testing.assert_array_equal(d[k], base[k])
            same = base["channels"] & d["channels"]
            np.testing.assert_array_equal(base["squared"][0][:, same], d["squared"][0][:, same])
            if view in ("camera", "swapped"):
                for n in (*GROUPS["numeric"], ev.MODELS.index("response_teacher_s0")):
                    np.testing.assert_array_equal(base["squared"][n], d["squared"][n])
        tab, values, errs = summary(name, split, h, d)
        ledger.extend(tab)
        info[view] = dict(ledger=h["ledger"], metrics=values)
        by[view] = errs
        rows[view] = d
    ref = rows["observed"]
    main = by["observed"]
    stats = dict(views=info, clusters=int(len(np.unique(ref["units"]))), windows=len(ref["row"]))
    outcomes = {}
    if split == "test":
        stats["relative_reduction_pct"], outcomes = primary(main, ref["units"], index)
    if name == "shear" and split in ("pairs", "new_surface"):
        stats["order_difference_pp"] = order_intervals(ref, 100 + index)
    # Pair the three joint seeds before drawing distinct episodes.
    comparisons = [("observed", "camera"), ("swapped", "camera"), ("no_contact", "observed")]
    comparisons = [(a, b) for a, b in comparisons if a in by and b in by]
    if comparisons:
        moving = sorted({v for pair in comparisons for v in pair})
        data = np.concatenate([by[k][GROUPS["joint"]] for k in moving], axis=0)
        shape = len(moving), len(lock.SEEDS)
        means = np.sqrt(data.mean(-1)).reshape(shape).mean(1)
        boots = sample(data, ref["units"], SEED + index + 201).reshape(*shape, -1).mean(1)
        stats["sensor_gain"] = {}
        for a, b in comparisons:
            left, right = moving.index(a), moving.index(b)
            stats["sensor_gain"][a + "_minus_" + b] = interval(
                means[left] - means[right], boots[left] - boots[right]
            )
    return ledger, stats, outcomes


def report(write=False):
    record = dict(registry=digest(lock.LOCK), draws=DRAWS, seed=SEED, panels={}, macro_pct={})
    rows = []
    contrasts = {}
    for i, (name, split) in enumerate(ev.PANELS):
        items, part, result = panel(name, split, i)
        label = name + "_" + split
        record["panels"][label] = part
        rows.extend(items)
        if result:
            contrasts[label] = result
        print(label, part["views"]["observed"]["metrics"]["rmse"], flush=True)
    ensure(len(contrasts) == 7, "Missing primary source")
    for k in ("parent", "numeric", "physical"):
        x = np.mean([record["panels"][m]["relative_reduction_pct"][k]["mean"] for m in contrasts])
        y = np.mean([v[k] for v in contrasts.values()], axis=0)
        record["macro_pct"][k] = interval(x, y)
    print(record["macro_pct"])
    columns = [
        "model",
        "source",
        "split",
        "view",
        "n",
        "clusters",
        "rmse",
        "translation_mm",
        "cart_rmse_mm",
        "order_pct",
    ]
    items = [{k: r.get(k, "") for k in columns} for r in rows]
    tables.setfile(OUT / "report.json", record, write)
    tables.setfile(OUT / "measurements.csv", tables.csv_text(items), write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    report(q.parse_args().write)
