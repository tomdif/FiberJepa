"""Unadapted phone transfer with paired participant intervals and a sign sensitivity check."""

from __future__ import annotations

import argparse

import numpy as np

from . import audit, contrasts, evidence, streams, tables
from . import external_motion as experiment
from .download import digest
from .robot_data import ensure

FIELDS = ("participant", "trial", "tick", "label")
PREFIXES = ("", "flipped_")


def validate(d, spec):
    p, trial, tick, label = (d[k] for k in FIELDS)
    n = spec["windows"]
    ensure(all(v.shape == (n,) and v.dtype.kind in "iu" for v in (p, trial, tick, label)), "Keys")
    people = np.unique(p)
    ensure(people.tolist() == list(range(1, 25)), "Missing person")
    trials = np.column_stack((p, trial, label))
    _, counts = np.unique(trials, axis=0, return_counts=True)
    ensure(len(counts) == spec["trials"] and (counts == spec["origins"]).all(), "Incomplete trials")
    ensure(len(np.unique(np.column_stack((trials, tick)), axis=0)) == n, "Duplicate forecast")
    for q in people:
        ensure(np.bincount(label[p == q]).tolist() == [12, 8, 24, 8, 8], "Activity weights")
    fields = set(FIELDS)
    for pre in PREFIXES:
        for kind in ("ar", "model", "hold"):
            key = pre + kind + "_error"
            v = d[key]
            ensure(v.shape == (n, len(streams.HORIZONS)) and (v >= 0).all(), "Squared errors")
            fields.add(key)
        for kind in ("linear", "model"):
            for size in [5, 18]:
                key = f"{pre}{kind}_{size}"
                v = d[key]
                ensure(
                    v.shape == (n,) and v.dtype.kind in "iu" and ((v >= 0) & (v < size)).all(),
                    "Choice",
                )
                fields.add(key)
    ensure(set(d) == fields, "Unexpected columns")
    return d


def person(d):
    return {
        k: experiment.per_person(d, x if k.endswith("_error") else x == d["label"])
        for k, x in d.items()
        if k not in FIELDS
    }


def pairs(d, other=None):
    x = person(d)
    y = person(other) if other is not None else x
    tests = {}
    for pre in PREFIXES:
        for size in [5, 18]:
            suffix = f"_{size}"
            alt = "model" if other is not None else "linear"
            tests[f"{pre}accuracy_{size}_pp"] = contrasts.Pair(
                x[pre + "model" + suffix], y[pre + alt + suffix], scale=100
            )
        for control in ["model"] if other is not None else ["ar", "hold"]:
            for j, h in enumerate(streams.HORIZONS):
                tests[f"{pre}rmse_vs_{control}_{50 * h}ms"] = contrasts.Pair(
                    x[pre + "model_error"][:, j], y[pre + control + "_error"][:, j], root=True
                )
    return contrasts.paired(tests, np.unique(d["participant"]))


def record(name, spec, reference):
    path = audit.ROOT / "external" / (name + ".npz")
    model = tables.identity(name)
    md, d = audit.checked(path, model)
    ensure(md["protocol"] == digest(experiment.LOCK) and md["data"] == spec["file"], "Protocol")
    validate(d, spec)
    baseline = tuple(k for k in d if "model" not in k)
    if reference is not None:
        evidence.exact(d, reference, baseline)
    summary = experiment.score(d)
    audit.close(summary, md["metrics"])
    matrices = {
        k: [
            np.bincount(v[d["label"] == c], minlength=int(k.split("_")[-1])).tolist()
            for c in range(5)
        ]
        for k, v in d.items()
        if k.endswith(("_5", "_18"))
    }
    return dict(
        model=model, source=md["sha256"], metrics=summary, comparisons=pairs(d), confusion=matrices
    ), d


def run(write=False):
    spec = experiment.check()
    out = {}
    base = None
    for name in tables.REPEATS:
        item, d = record(name, spec, base)
        if base is None:
            base = d
        else:
            item["against_primary"] = pairs(d, base)
        out[name] = item
    keys = [k for k in out[tables.BASE]["metrics"] if k.startswith("model_")]
    seeds = {}
    for k in keys:
        v = np.array([a["metrics"][k] for a in out.values()])
        seeds[k] = dict(
            mean=v.mean(0).tolist(), minimum=v.min(0).tolist(), maximum=v.max(0).tolist()
        )
    report = dict(
        protocol=digest(experiment.LOCK),
        labels=list(experiment.NAMES),
        names=tables.REPEATS,
        models=out,
        seeds=seeds,
    )
    tables.setfile(tables.FOLDER / "external.json", report, write)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    data = run(p.parse_args().write)
    first = data["models"][tables.BASE]
    for k, v in first["comparisons"].items():
        print(k, *(round(i, 5) for i in (v["difference"], *v["ci95"])))
