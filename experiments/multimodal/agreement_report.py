"""Reproduce the sensor mismatch and microphone studies from numeric ledgers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import agreement_audio as audio
from . import agreement_data as data
from . import agreement_fit as fit
from . import agreement_lock as lock
from . import audit, contrasts, tables
from .download import digest
from .robot_data import ensure

OUTPUT = tables.FOLDER / "agreement"


def credit(logits):
    """Uniform credit among tied maxima. Return each selected class probability."""
    top = logits == logits.max(axis=-1, keepdims=True)
    return top / top.sum(axis=-1, keepdims=True)


def measures(y):
    ensure(
        y.ndim == 3
        and y.shape[1] == y.shape[2] >= 4
        and np.isfinite(y).all()
        and np.allclose(y.sum(2), 1, atol=0.000001, rtol=0)
        and (y >= 0).all()
        and (y <= 1).all(),
        "Invalid agreement probabilities",
    )
    chosen = credit(y)
    clean = chosen[:, 0, 0]
    correct = np.diagonal(chosen, axis1=1, axis2=2)[:, 1:]
    best = correct.mean(1)
    forced = np.diagonal(credit(y[:, 1:, 1:]), axis1=1, axis2=2).mean(1)
    return dict(
        clean=clean,
        flagged=1 - chosen[:, 1:, 0].mean(1),
        located=best,
        balanced=(clean + best) / 2,
        forced=forced,
        specific=correct.mean(0),
    )


def ledger(source, part, name, registered):
    path = fit.ROOT / name / part / (source + ".npz")
    meta = audit.record(path.with_suffix(".json"))
    a = audit.arrays(path)
    ensure(set(a) == {"row", "episode", "pair", "prediction"}, "Unexpected data")
    n, c, _ = a["prediction"].shape
    meta_base = dict(
        name=name,
        variant=registered["variant"],
        source=source,
        split=part,
        parent=registered["parent"],
        model=registered["sha256"],
        data=audit.pack_hash(source.split("_")[0], part),
        sha256=digest(path),
    )
    tracking = {k: a[k] for k in ("row", "episode", "pair")}
    # Recompute the hash over numerical indices independently of the features.
    import hashlib

    acc = hashlib.sha256()
    for k in sorted(tracking):
        acc.update(k.encode())
        acc.update(tracking[k].tobytes())
    pairs, counts = np.unique(a["pair"], return_counts=True)
    ensure(len(pairs) and len(np.unique(counts)) == 1 and (counts[0] % 2) == 0, "Pair sizes")
    ensure(np.array_equal(a["pair"], np.repeat(np.arange(len(pairs)), counts[0])), "Order")
    episodes = a["episode"].reshape(len(pairs), -1, 2)
    ensure(
        len(np.unique(episodes)) == 2 * len(pairs) and (episodes == episodes[:, :1]).all(),
        "Reused donor",
    )
    if source == "soundact_same":
        ensure((episodes[:, :, 0] // 1000 == episodes[:, :, 1] // 1000).all(), "Cross-task pair")
    if source == "shear":
        ensure((episodes % 2 == 0).all(), "Duplicated contact source")
    names = registered["training"].get(source.split("_")[0], {}).get("names", meta["names"])
    ensure(
        c == 1 + len(set(names))
        and n == len(a["row"])
        and all(len(x) == n for x in tracking.values()),
        "Missing input",
    )
    expected = dict(**meta_base, names=names, inputs=acc.hexdigest(), cases=n, pairs=len(pairs))
    ensure(meta == expected, "Inconsistent assignment")
    measures_by_row = measures(a["prediction"])
    output = {k: float(v.mean()) for k, v in measures_by_row.items() if k != "specific"}
    sensors = dict(zip(names, measures_by_row["specific"].tolist(), strict=True))
    blocks = measures_by_row["balanced"].reshape(len(pairs), -1).mean(1)
    return dict(**meta, **output, sensors=sensors), blocks


def compare(sources, first, second, draws=contrasts.DRAWS):
    """Give each source equal weight regardless of the number of independent pairs."""
    counts = [len(first[k]) for k in sources]
    weights = np.repeat(sum(counts) / (len(counts) * np.array(counts, float)), counts)
    strata = np.repeat(np.arange(len(counts)), counts)

    def pool(side):
        return weights * np.concatenate([side[k] for k in sources])

    contrast = contrasts.Pair(pool(first), pool(second), scale=100.0)
    return contrasts.paired(
        {"delta": contrast}, np.arange(sum(counts)), strata=strata, draws=draws
    )["delta"]


def microphones(prefix, parent, part, registered):
    path = fit.ROOT / prefix / (part + ".npz")
    trials = audit.arrays(path)
    meta = audit.record(path.with_suffix(".json"))
    expected = dict(
        sha256=digest(path),
        parent=tables.identity(parent),
        source=audit.pack_hash("soundact", part),
        split=part,
        scorer=digest(Path(audio.__file__)),
        heads={k: d["sha256"] for k, d in registered.items()},
    )
    ensure(meta == expected, "Changed microphone check")
    src = audit.ROOT / "synchrony" / parent / (part + ".npz")
    base = audit.arrays(src)
    receipt = audit.record(src.with_suffix(".json"))
    ensure(
        digest(src) == receipt["sha256"]
        and receipt["model"] == meta["parent"]
        and receipt["data"] == meta["source"],
        "Changed motion ledger",
    )
    for k in ("row", "cluster", "exchange", "rotate"):
        ensure(np.array_equal(base[k], trials[k]), "Changed mismatch")
    cluster = base["cluster"]
    episodes = np.unique(cluster)

    def avg(x):
        return float(np.mean([x[cluster == e].mean(dtype=np.float64) for e in episodes]))

    results = {}
    intervals = {}
    for v in fit.VARIANTS:
        out = {}
        distances = {}
        for mode in audio.MODES:
            p = trials[v + "_" + mode]
            ensure(
                p.shape == cluster.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
                "Invalid scores",
            )
            reject = p >= audio.THRESHOLD
            corrected = np.where(reject, base["silent"], base[mode])
            distances[mode] = corrected
            out[mode] = dict(
                observed_cm=avg(base[mode]),
                filtered_cm=avg(corrected),
                muted_cm=avg(base["silent"]),
                muted_rate=avg(reject),
            )
            intervals[v + "_" + mode] = contrasts.Pair(corrected, base[mode])
        for mode in audio.MODES[1:]:
            corrected = (distances["full"] + distances[mode]) / 2
            mixed = (base["full"] + base[mode]) / 2
            out["mix_" + mode] = dict(observed_cm=avg(mixed), filtered_cm=avg(corrected))
            intervals[v + "_mix_" + mode] = contrasts.Pair(corrected, mixed)
        results[v] = out
    return dict(
        episodes=len(episodes),
        windows=len(cluster),
        meta=meta,
        baseline=receipt["sha256"],
        results=results,
        filtered_minus_raw=contrasts.paired(intervals, cluster, equal=True),
    )


def study(prefix=fit.PREFIX, parent=fit.PARENT, write=False, output=OUTPUT):
    registered = lock.run(prefix, parent)
    rows = []
    for part in ("dev", "test"):
        sources = (*data.DOMAINS, "soundact_same")
        records = {}
        groups = {}
        for v in fit.VARIANTS:
            name = prefix + "_" + v
            records[v] = {}
            groups[v] = {}
            for source in sources:
                info, block = ledger(source, part, name, registered[name])
                ensure(
                    info["inputs"] == registered_inputs(records, source, info),
                    "Different base records",
                )
                groups[v][source] = block
                records[v][source] = info
                rows.append(
                    dict(
                        split=part,
                        source=source,
                        head=v,
                        **{
                            k: info[k]
                            for k in (
                                "cases",
                                "pairs",
                                "clean",
                                "flagged",
                                "located",
                                "forced",
                                "balanced",
                            )
                        },
                    )
                )
        diffs = {}
        for tag, panel in (
            ("all", data.DOMAINS),
            ("removed", data.SKIP),
            *((s, [s]) for s in sources),
        ):
            diffs[tag] = {
                v: compare(panel, groups["predictive"], groups[v]) for v in ("direct", "transfer")
            }
        means = {
            v: float(np.mean([records[v][k]["balanced"] for k in data.DOMAINS]))
            for v in fit.VARIANTS
        }
        probes = microphones(prefix, parent, part, registered)
        result = dict(
            summary=means,
            parents=registered,
            draws=contrasts.DRAWS,
            seed=contrasts.SEED,
            predictive_minus_control_pp=diffs,
            records=records,
            microphones=probes,
        )
        tables.setfile(output / (part + ".json"), result, write)
        print(part, means, diffs["all"]["direct"])
        print(probes["results"]["predictive"])
    tables.setfile(output / "results.csv", tables.csv_text(rows), write)


def registered_inputs(records, source, info):
    expected = records["predictive"].get(source, info)
    ensure(expected["names"] == info["names"], "Changed sensor names")
    return expected["inputs"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    study(write=p.parse_args().write)
