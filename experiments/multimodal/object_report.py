"""Recover keyed object AP and within-sensor geometry from numerical rank ledgers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from fiberjepa import geometry

from . import audit, continual_lock, joint_lock, spoken_data, tables
from . import object_probe as probe
from .download import digest
from .robot_data import ensure

ROOT = tables.FOLDER / "objects"
SEEDS = (0, 42, 3072)
FITS = tuple(f"shared12_s{i}" for i in SEEDS)
PAIRS = tuple(f"omit_{kind}_s{i}" for kind in probe.SENSORS for i in SEEDS)
GROUPS = {
    "preview": ("unified_s0", "shared12_s0"),
    "continual": ("unified_s0", *continual_lock.RUNS),
    "teaching": (*FITS, *PAIRS),
    "size": ("voice_micro42", "shared12_s42", "voice_base42", "voice_large42"),
    "integration": ("shared12_s0", *joint_lock.RUNS),
}
BOOTSTRAP = 2000


def unpack(data, n):
    ensure(
        data.dtype == np.uint8 and data.shape == (2, 80, (n + 7) // 8),
        "Unexpected ledger dimensions",
    )
    flags = np.unpackbits(data, axis=-1)
    ensure(not flags[:, :, n:].any(), "Nonzero padding")
    return flags[:, :, :n].astype(bool)


def unrank(order, y):
    n = y.shape[1]
    ensure(
        order.shape == y.shape
        and order.dtype == np.uint16
        and (np.sort(order) == np.arange(n)).all(),
        "Invalid photo ranks",
    )
    raw = np.empty_like(y)
    np.put_along_axis(raw, order, y, axis=1)
    return raw.T.copy()


def spectrum(s, rows):
    g = geometry.Spectrum(**s)
    ensure(all(math.isfinite(x) for x in s.values() if x is not None), "Nonfinite spectrum")
    ensure(
        rows == g.rows and g.rank_ceiling == min(g.width, rows - 1) and 0 <= g.zero_rows <= rows,
        "Representation dimensions",
    )
    ensure(0 <= g.centered_rms <= g.rms + 1e-9 and 0 <= g.variance_fraction <= 1, "Energy")
    if g.rms:
        ensure(abs((g.centered_rms / g.rms) ** 2 - g.variance_fraction) < 1e-9, "Energy fraction")
    ensure((g.mean_cosine is None) == (rows - g.zero_rows < 2), "Missing cosine")
    if g.mean_cosine is not None:
        ensure(-1 <= g.mean_cosine <= 1, "Pair similarity")
    ensure(
        0 <= g.participation_ratio <= g.effective_rank + 1e-9 <= g.rank_ceiling + 2e-9
        and 0 <= g.dimensions_90 <= g.rank_ceiling
        and 0 <= g.leading_share <= 1,
        "Rank",
    )
    ensure((g.variance_fraction == 0) == (g.effective_rank == 0), "Constant measurement")
    return s


def read(name, part):
    path = probe.DEST / part / (name + ".npz")
    doc = audit.record(path.with_suffix(".json"))
    ensure(
        doc["name"] == name
        and doc["model"] == probe.identity(name, part)
        and doc["ledger"] == digest(path),
        "Different model or ledger",
    )
    ensure(
        doc["split"] == part
        and doc["batch"] == 256
        and doc["index"] == digest(spoken_data.INDEX)
        and doc["annotations"] == audit.record(spoken_data.PIN)[spoken_data.ANNOTATIONS]["sha256"],
        "Source",
    )
    ensure(
        doc["script"] == digest(Path(probe.__file__))
        and doc["geometry"] == digest(Path(geometry.__file__)),
        "Evaluator",
    )
    ensure(
        doc["categories"] == sorted(set(doc["categories"]))
        and len(doc["categories"]) == 80
        and len(doc["train_positive"]) == 80
        and all(0 <= i <= probe.SUPPORT for i in doc["train_positive"]),
        "Categories",
    )
    reference = audit.record(spoken_data.INDEX)["splits"][part]
    raw = audit.arrays(path)
    keys = [s + "_" + k for s in probe.SENSORS for k in probe.POINTS]
    ensure(set(raw) == set(keys) | {"order"} and set(doc["results"]) == set(keys), "Feature views")
    stats = {}
    main = None
    totals = {}
    for k in keys:
        sensor = k.split("_")[0]
        n = reference["images" if sensor == "rgb" else "recordings"]
        d = doc["results"][k]
        ensure(d["rows"] == n, "Missing records")
        y, end = unpack(raw[k], n)
        count = y.sum(1)
        link = "photos" if sensor == "rgb" else "captions"
        ensure(np.array_equal(totals.setdefault(link, count), count), "Different label counts")
        ap = probe.average_precision(y, end)
        ensure(len(d["ap"]) == 80 and np.allclose(ap, d["ap"], rtol=0, atol=1e-12), "AP mismatch")
        stats[k] = dict(map=float(ap.mean()), ap=ap.tolist(), geometry=spectrum(d["geometry"], n))
        if k == probe.PRIMARY:
            order = raw["order"]
            labels = unrank(order, y)
            ensure(probe.fingerprint(labels) == doc["evaluation_labels"], "Different labels")
            main = (order, y, end)
    shared = {
        k: doc[k]
        for k in (
            "split",
            "index",
            "annotations",
            "support",
            "support_labels",
            "evaluation_labels",
            "categories",
            "train_positive",
        )
    }
    shared["positive"] = {k: v.tolist() for k, v in totals.items()}
    return (
        dict(
            name=name,
            model=doc["model"],
            parameters=doc["count"],
            receipt=digest(path.with_suffix(".json")),
            scores=stats,
        ),
        main,
        shared,
    )


def sampling(n, draws=BOOTSTRAP):
    ensure(n > 1 and draws >= 1, "Invalid resample")
    rng = np.random.default_rng(975411)
    return np.stack(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(draws)]
    ).astype(np.int32)


def resample(main, weights):
    """Gather only at positive thresholds. Include every tied item in the denominator."""
    order, y, end = main
    ensure(
        weights.ndim == 2
        and weights.shape[1] == y.shape[1]
        and weights.dtype.kind in "iu"
        and (weights >= 0).all()
        and (weights.sum(1) == y.shape[1]).all(),
        "Bootstrap layout",
    )
    out = np.zeros(len(weights), dtype=np.float64)
    for row, hits, boundaries in zip(order, y, end, strict=True):
        pos = np.flatnonzero(hits)
        if not len(pos):
            continue
        right = np.flatnonzero(boundaries)
        finish = right[np.searchsorted(right, pos)]
        last = np.searchsorted(pos, finish, side="right") - 1
        for start in range(0, len(weights), 128):
            block = slice(start, start + 128)
            ranked = np.take(weights[block], row, axis=1)
            total = np.cumsum(ranked, axis=1, dtype=np.int32)[:, finish]
            positive = ranked[:, pos]
            count = np.cumsum(positive, axis=1, dtype=np.int32)
            precision = count[:, last] / np.maximum(1, total)
            out[block] += (precision * positive).sum(1) / np.maximum(1, count[:, -1])
    return out / len(y)


def paired(records, mains, pairs):
    weights = sampling(len(mains[pairs[0][0]][0][0]))
    results = []
    for first, second in pairs:

        def score(k):
            return records[k]["scores"][probe.PRIMARY]["map"]

        values = resample(mains[first], weights) - resample(mains[second], weights)
        results.append((score(first) - score(second), values))

    def detail(p, v):
        return dict(change=float(p), interval=np.quantile(v, [0.025, 0.975]).tolist())

    seeds = [detail(p, v) for p, v in results]
    return dict(
        draws=BOOTSTRAP,
        pairs=pairs,
        individual=seeds,
        mean=detail(np.mean([p for p, _ in results]), np.mean([v for _, v in results], axis=0)),
    )


def run(group, write=False):
    part = "dev" if group == "preview" else "val"
    records = {}
    mains = {}
    reference = None
    rows = []
    for name in GROUPS[group]:
        record, main, info = read(name, part)
        ensure(reference is None or info == reference, "Unpaired object data")
        reference = info
        records[name] = record
        mains[name] = main
        for k, d in record["scores"].items():
            rows.append(
                dict(
                    model=name,
                    input=k,
                    parameters=record["parameters"],
                    map=d["map"],
                    **d["geometry"],
                )
            )
    out = dict(part=part, source=reference, records=records)
    if group == "teaching":
        pairs = [[f"shared12_s{i}", f"omit_audio_s{i}"] for i in SEEDS]
    elif group == "integration":
        pairs = [["fiber13_s0", "shared12_s0"]]
    elif group == "size":
        pairs = [["voice_large42", "shared12_s42"]]
    else:
        pairs = [["shared12_s0", "unified_s0"]]
    out["photo"] = paired(records, mains, pairs)
    tables.setfile(ROOT / (group + ".json"), out, write)
    tables.setfile(ROOT / (group + ".csv"), tables.csv_text(rows), write)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=tuple(GROUPS))
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report = run(a.group, a.write)
    print(json.dumps(report["photo"]))
