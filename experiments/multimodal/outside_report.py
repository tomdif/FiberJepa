"""Paired, date-blocked scores for forecasts on sensors absent from pretraining."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_lock, audit, outside, outside_data, outside_scalar, prior, tables
from .download import digest
from .robot_data import ensure

OUTPUT = tables.FOLDER / "outside"
MODELS = (*tables.REPEATS, adaptive_lock.PARENT, adaptive_lock.PRIMARY)
COMMON = ("repeat", "day", "prefix", "recent")
DRAWS = 20000
SEED = 2971
TARGETS = outside.HORIZONS


def timing(data, lo, hi):
    t = data["origin"]
    for key, kind in (("origin", "<i4"), ("block", "<i4"), ("latest", "<i4"), ("pairs", "<i2")):
        ensure(data[key].shape == (len(t),) and data[key].dtype == kind, "Invalid time axis")
    ensure(
        len(t) > 0 and t[0] >= lo and t[-1] + TARGETS[-1] < hi and (np.diff(t) > 0).all(),
        "Overlapping or out-of-range targets",
    )
    block = data["block"]
    ensure(np.array_equal(block, lo + (t - lo) // outside.BLOCK * outside.BLOCK), "Block mismatch")
    n = data["pairs"]
    last = data["latest"]
    ensure(
        (
            (n >= 32)
            & (n <= outside.CAPACITY)
            & (last <= block)
            & (last >= block - outside.LOOKBACK + TARGETS[-1] + n - 1)
        ).all(),
        "Unavailable support",
    )
    mask = np.diff(block) == 0
    ensure(
        (np.diff(n)[mask] == 0).all() and (np.diff(last)[mask] == 0).all(),
        "Context changed within a block",
    )


def original(name, split, data):
    """Optional reconstruction from the normalized recordings, without neural inference."""
    x = torch.from_numpy(outside_data.load(name))
    rows = []
    for first, pairs, query in outside.groups(x, split):
        usable = query[outside.changes(x, query).isfinite().all((1, 2))]
        for t in usable.tolist():
            rows.append([t, first, len(pairs), int(pairs[-1]) + TARGETS[-1]])
    for key, ref in zip(("origin", "block", "pairs", "latest"), np.array(rows).T, strict=True):
        ensure(np.array_equal(data[key], ref), "Calendar changed")
    y = outside.changes(x, torch.tensor(data["origin"])).square().mean(-1).numpy()
    ensure(
        np.allclose(y, data["squared"][:, :, 0], atol=1e-7, rtol=1e-6), "Different observed changes"
    )


def read(model, name, split, spec):
    dest = outside.FOLDER / model / split / (name + ".npz")
    meta = dest.with_suffix(".json")
    report = audit.record(meta)
    d = audit.arrays(dest)
    n = len(d["origin"])
    plain = model == prior.NAME
    identity = outside_scalar.IDENTITY if plain else tables.identity(model)
    ref = dict(
        name=name,
        split=split,
        series=spec["sha256"],
        model=identity,
        implementation=outside.source(),
        ledger=digest(dest),
    )
    if plain:
        ref["implementation"]["scalar"] = digest(Path(outside_scalar.__file__))
        ensure(
            set(d) == {"origin", "squared"}
            and d["origin"].dtype == "<i4"
            and d["squared"].shape == (n, len(TARGETS)),
            "Invalid scalar estimates",
        )
    else:
        ref.update(
            block=outside.BLOCK,
            capacity=outside.CAPACITY,
            ridge=outside.RIDGE,
            history=outside.HISTORY,
            lookback=outside.LOOKBACK,
            horizons=list(TARGETS),
            methods=list(outside.METHODS),
            device="cpu",
            torch=report["torch"],
        )
        ensure(
            set(d) == {"origin", "block", "pairs", "latest", "squared"}
            and d["squared"].shape == (n, len(TARGETS), len(outside.METHODS)),
            "Invalid forecast shape",
        )
        timing(d, *spec["splits"][split])
    ensure(
        report == ref and d["squared"].dtype == "<f4" and (d["squared"] >= 0).all(),
        "Forecast record mismatch",
    )
    return d, dict(model=identity, ledger=report["ledger"], record=digest(meta))


def station(models, name, split, spec, raw=False):
    fields, provenance = {}, {}
    for model in (*models, prior.NAME):
        data, record = read(model, name, split, spec)
        provenance[model] = record
        if model == models[0]:
            first = data
            if raw:
                original(name, split, data)
        for k in data.keys() - {"squared"}:
            ensure(np.array_equal(first[k], data[k]), "Methods saw different origins or context")
        if model == prior.NAME:
            fields[model] = data["squared"]
            continue
        for j, k in enumerate(outside.METHODS):
            key = k if k in COMMON else model + "/" + k
            value = data["squared"][:, :, j]
            if key in fields:
                ensure(np.array_equal(fields[key], value), "Different control forecasts")
            fields[key] = value
    lo, hi = spec["splits"][split]
    width = 7 * 1440 // spec["minutes"]
    n = (hi - TARGETS[-1] - lo + width - 1) // width
    idx = (first["origin"] - lo) // width
    count = np.bincount(idx, minlength=n)
    # Sum in double precision within each week before resampling.
    total = np.zeros((n, len(fields), len(TARGETS)), dtype=np.float64)
    np.add.at(total, idx, np.stack(list(fields.values()), axis=1))
    return tuple(fields), count, total, provenance


def samples(stations, draws):
    """Use the same dates at each site. Each station gets one vote, independent of missingness."""
    estimates = None
    for count, loss in stations:
        n = draws @ count
        ensure((n > 0).all(), "No scored origins in a resampled station")
        shape = (len(draws), *loss.shape[1:])
        errs = draws @ loss.reshape(len(count), -1)
        rmse = np.sqrt(errs / n[:, None]).reshape(shape)
        if estimates is None:
            estimates = rmse
        else:
            estimates += rmse
    return estimates / len(stations)


def comparisons(models):
    yield "prefix", "repeat"
    yield "recent", "prefix"
    yield prior.NAME, "repeat"
    yield prior.NAME, "prefix"
    for name in models:
        head = name + "/"
        for baseline in ("repeat", "prefix", prior.NAME):
            yield head + "frozen", baseline
        yield head + "reverse", head + "frozen"
        for mode in ("numeric", "latent", "joint"):
            yield head + "prefix_" + mode, "prefix"
            yield head + mode, "recent"
        yield head + "joint", head + "prefix_joint"
        if name != models[0]:
            yield head + "frozen", models[0] + "/frozen"
    if adaptive_lock.PRIMARY in models and adaptive_lock.PARENT in models:
        yield adaptive_lock.PRIMARY + "/frozen", adaptive_lock.PARENT + "/frozen"


def scores(models, split, kind, dataset, raw=False):
    entries, records, sites = [], {}, {}
    keys = None
    for name, spec in dataset.items():
        if spec["kind"] != kind:
            continue
        fields, count, loss, provenance = station(models, name, split, spec, raw)
        if keys is None:
            keys = fields
            calendar = (spec["splits"][split], spec["minutes"], spec["first"], spec["last"])
        ensure(
            keys == fields
            and calendar == (spec["splits"][split], spec["minutes"], spec["first"], spec["last"]),
            "Station clocks differ",
        )
        entries.append((count, loss))
        records[name] = provenance
        sites[name] = dict(
            origins=int(count.sum()),
            weeks=count.tolist(),
            rmse=dict(zip(fields, np.sqrt(loss.sum(0) / count.sum()).tolist(), strict=True)),
        )
    ensure(len(entries) == (12 if kind == "air" else 1), "Missing series")
    n = len(entries[0][0])
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(np.float64)
    dist = samples(entries, np.vstack((np.ones((1, n)), weights)))
    result = dict(
        horizons=TARGETS,
        stations=sites,
        records=records,
        seed=SEED,
        draws=DRAWS,
        blocks=n,
        rmse=dict(zip(keys, dist[0].tolist(), strict=True)),
    )
    pairs = {}
    for a, b in comparisons(models):
        diff = dist[:, keys.index(a)] - dist[:, keys.index(b)]
        low, high = np.quantile(diff[1:], [0.025, 0.975], axis=0)
        pairs[a + " minus " + b] = dict(
            change=diff[0].tolist(), low=low.tolist(), high=high.tolist()
        )
    result.update(paired=pairs)
    return result


def run(write=False, raw=False, models=MODELS, output=OUTPUT):
    dataset = audit.record(outside_data.INDEX)
    annotated = []
    for part in ("dev", "test"):
        for kind in outside_data.INTERVAL:
            result = scores(models, part, kind, dataset, raw=raw)
            tables.setfile(output / (part + "_" + kind + ".json"), result, write)
            origins = sum(entry["origins"] for entry in result["stations"].values())
            for method, values in result["rmse"].items():
                annotated.append(
                    dict(
                        split=part,
                        source=kind,
                        origins=origins,
                        method=method,
                        **{f"step{h}": x for h, x in zip(TARGETS, values, strict=True)},
                    )
                )
            print(
                part,
                kind,
                origins,
                {
                    k: round(v[-1], 5)
                    for k, v in result["rmse"].items()
                    if k in (*COMMON, prior.NAME) or k.endswith("/frozen")
                },
                flush=True,
            )
    tables.setfile(output / "forecast.csv", tables.csv_text(annotated), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--raw",
        action="store_true",
        help="Reconstruct all masks and the hold control from the UCI downloads.",
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.write, a.raw)
