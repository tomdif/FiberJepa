"""Check paired sensor-removal controls against the original motor ledger."""

from __future__ import annotations

import argparse

import numpy as np

from . import audit, tables
from . import instruments as job
from . import motor_report as mr
from .download import digest
from .robot_data import ensure

MODES = job.MODES
PAIRS = (
    ("absent", "layout"),
    ("layout", "reciprocal"),
    ("neighbor", "reciprocal"),
    ("shuffled", "reciprocal"),
    ("layout", "direct"),
    ("layout", "measured"),
)
OUT = mr.OUT / "instruments"


def read(name, split):
    path = job.path(name, split)
    data = audit.arrays(path)
    h = audit.record(path.with_suffix(".json"))
    ensure(h == dict(job.spec(name, split), ledger=digest(path)), "Wrong measurement identifiers")
    n = len(data["row"])
    e = data["squared"]
    ensure(
        e.shape[:3] == (len(MODES), 3, n)
        and (e >= 0).all()
        and len(np.unique(data["support"])) == 4096
        and len(np.unique(data["row"])) == n,
        "Broken ledger",
    )
    ensure(
        data["imputation"].shape == (len(MODES), n) and not data["imputation"][0].any(),
        "Wrong target",
    )
    if split != "dev":
        for j, view in enumerate(("observed", "no_contact")):
            other, match = mr.read(name, split, view)
            for k in ("episode", "row"):
                np.testing.assert_array_equal(data[k], match[k])
            np.testing.assert_allclose(
                e[j], match["squared"][mr.GROUPS["joint"]], rtol=1e-6, atol=1e-8
            )
    if name == "shear":
        np.testing.assert_allclose(
            (data["cart"] - data["truth"]) ** 2, e[:, :, :, 2], rtol=1e-6, atol=1e-7
        )
    return data, h


def comparison(values):
    return {a + "_minus_" + b: values[MODES.index(a)] - values[MODES.index(b)] for a, b in PAIRS}


def panel(name, split, index):
    d, h = read(name, split)
    sq = d["squared"].astype(float)
    unit = d["episode"] // 2 if name == "shear" else d["episode"]
    count = len(unit)
    state = sq.mean(-1)
    means = np.sqrt(state.mean(-1)).mean(1)
    pred = np.sqrt(d["imputation"].astype(float).mean(1))
    point = comparison(means)
    report = dict(sha256=h["ledger"], windows=count, units=len(np.unique(unit)), values={})
    if split != "dev":
        draws = mr.sample(state.reshape(-1, count), unit, seed=181560 + index)
        dist = comparison(draws.reshape(*means.shape, 3, -1).mean(1))
        report["differences"] = {k: mr.interval(v, dist[k]) for k, v in point.items()}
    extra = {}
    if name == "shear" and split in ("pairs", "new_surface"):
        np.testing.assert_array_equal(d["episode"], np.arange(count))
        dx = np.diff(d["cart"].astype(float).reshape(len(MODES), 3, -1, 2), axis=-1).squeeze(-1)
        prod = dx * np.diff(d["truth"].astype(float).reshape(-1, 2), axis=-1).ravel()
        extra = {
            "incorrect": (prod < 0).sum(2),
            "ties": (prod == 0).sum(2),
            "correct": (prod > 0).sum(2),
        }
        ensure((sum(extra.values()) == count // 2).all(), "Missing pairs")
        extra["credit_pct"] = 100 * ((prod > 0) + 0.5 * (prod == 0)).mean((1, 2))
    rows = []
    for j, m in enumerate(MODES):
        value = dict(
            rmse=round(float(means[j]), 9),
            by_seed=np.sqrt(state[j].mean(1)).round(9).tolist(),
            contact_rmse=None if m == "absent" else round(float(pred[j]), 9),
        )
        if extra:
            value.update({k: v[j].tolist() for k, v in extra.items()})
        report["values"][m] = value
        rows.append(
            dict(
                source=name,
                split=split,
                method=m,
                n=count,
                units=report["units"],
                rmse=value["rmse"],
                contact_rmse=value["contact_rmse"],
                order_pct=value.get("credit_pct", ""),
            )
        )
    print(name, split, means.round(5), flush=True)
    return report, rows


def run(write=False):
    report = dict(seed=181560, draws=mr.DRAWS, registry=digest(job.lock.LOCK), panels={})
    rows = []
    for i, (name, split) in enumerate((*job.PANELS, *((n, "dev") for n in job.NAMES))):
        val, data = panel(name, split, i)
        report["panels"][name + "_" + split] = val
        rows.extend(data)
    tables.setfile(OUT.with_suffix(".csv"), tables.csv_text(rows), write)
    tables.setfile(OUT.with_suffix(".json"), report, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(q.parse_args().write)
