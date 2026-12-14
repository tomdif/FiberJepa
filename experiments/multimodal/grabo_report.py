"""Reconstruct spoken-navigation results from per-listener confusion counts only."""

from __future__ import annotations

import argparse

import numpy as np

from . import audit, continual_lock, grabo, grabo_data, tables
from .robot_data import ensure

OUTPUT = tables.FOLDER / "grabo"
MODELS = (tables.BASE, *continual_lock.RUNS)


def validate(key, x, split):
    n = len(grabo_data.PEOPLE[split])
    mode, method, variant = key.split("_")
    k = grabo_data.LABELS
    ensure(
        x.shape == (n, k, k) and x.dtype == "<f8" and np.isfinite(x).all() and (x >= 0).all(),
        "Invalid confusion data",
    )
    if mode == "direct":
        ensure(
            method in ("audio", "predict") and variant in ("english", "dutch"), "Invalid prompts"
        )
    else:
        ensure(
            method in grabo.FAMILIES and mode in ("across", "compose", "same1", "same4"),
            "Unknown feature set",
        )
        ensure(
            variant in ("factors", "restricted" if mode == "compose" else "closed"),
            "Invalid label set",
        )
    counts = np.full(k, grabo_data.PER - (int(mode[-1]) if mode.startswith("same") else 0))
    if mode == "compose":
        unseen = np.isin(np.arange(1, k + 1), grabo.OMIT)
        counts[~unseen] = 0
        if variant == "restricted":
            ensure(not (x[:, :, ~unseen] > 0).any(), "Ineligible alternative")
    ensure(np.allclose(x.sum(2), counts, atol=1e-10, rtol=0), "Missing or duplicate queries")
    return counts


def measure(key, x, split):
    counts = validate(key, x, split)
    y = np.arange(len(counts))
    attrs = [grabo_data.semantics(i) for i in y]
    same = {"identity": np.eye(len(y), dtype=bool)}
    for part in ("operation", "speed", "destination"):
        fields = {"operation": slice(0, 1), "speed": slice(1, 2), "destination": slice(2, None)}[
            part
        ]
        same[part] = np.array([[a[fields] == b[fields] for b in attrs] for a in attrs])
    rows = {}
    for name, mask in same.items():
        rate = x[:, mask].sum(1) / counts.sum()
        rows[name] = dict(speakers=rate.tolist(), mean=float(rate.mean()))
    return dict(queries=int(len(x) * counts.sum()), **rows)


def read(name, split):
    path = grabo.ROOT / name / (split + ".npz")
    meta = grabo.metadata(name, split, path)
    ensure(audit.record(path.with_suffix(".json")) == meta, "Incorrect speech ledger")
    d = audit.arrays(path)
    ensure(len(d) == 36, "Missing method")
    return meta, d


def run(write=False, names=MODELS, output=OUTPUT, splits=grabo.SPLITS):
    rows = []
    for split in splits:
        out = {}
        for name in names:
            spec, d = read(name, split)
            if name == names[0]:
                base = d
            for key, x in d.items():
                if "_acoustic_" in key:
                    ensure(np.array_equal(base[key], x), "Changed spectral baseline")
            scores = {k: measure(k, x, split) for k, x in d.items()}
            out[name] = dict(evidence=spec, scores=scores)
            for key, v in scores.items():
                s = v["identity"]
                parent = out[names[0]]["scores"][key]["identity"]
                rows.append(
                    dict(
                        name=name,
                        split=split,
                        method=key,
                        n=v["queries"],
                        accuracy=s["mean"],
                        difference=s["mean"] - parent["mean"],
                        **{f"speaker{i + 1}": a for i, a in enumerate(s["speakers"])},
                        **{k: v[k]["mean"] for k in ("operation", "speed", "destination")},
                    )
                )
            print(name, split, round(scores["across_predict_closed"]["identity"]["mean"], 5))
        tables.setfile(output / (split + ".json"), out, write)
    tables.setfile(output / "commands.csv", tables.csv_text(rows), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
