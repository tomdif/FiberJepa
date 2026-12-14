"""Cross the target gradient rule and key choice on the same photographs and recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import (
    audit,
    contrasts,
    evidence,
    object_probe,
    object_report,
    overlap_eval,
    spoken_data,
    spoken_eval,
    spoken_keys,
    spoken_report,
    tables,
)
from . import overlap_lock as lock
from .download import digest
from .robot_data import ensure

DEST = tables.FOLDER / "aspects"
TRAINING = ("standard", *lock.RULES)
READOUTS = ("universal", "reciprocal")
DIRECTIONS = tuple((n, x, y) for n, x, y in spoken_eval.tasks() if n.startswith("predict_"))
PRIMARY = ("text_to_audio", "audio_to_text", "audio_to_rgb", "text_to_rgb")


def name(rule, seed):
    ensure(rule in TRAINING and seed in lock.SEEDS, "Unknown system")
    return f"shared12_s{seed}" if rule == "standard" else f"aspect_{rule}_s{seed}"


def key(readout, n):
    ensure(readout in (*READOUTS, "component"), "Unknown key")
    return n if readout == "universal" else readout + "_" + n


def read(run, split, identity):
    path = audit.ROOT / "overlap" / run / (split + ".npz")
    meta, raw = audit.checked(path, identity)
    ref = audit.record(spoken_keys.INDEX)
    ensure(
        meta["split"] == split
        and meta["source"] == ref["source"] == digest(spoken_data.INDEX)
        and meta["batch"] == 256
        and meta["block"] == 512
        and meta["ks"] == list(spoken_eval.K)
        and meta["evaluator"] == lock.SCORE == digest(Path(overlap_eval.__file__)),
        "Different scorer or gallery",
    )
    spoken_report.grouping(raw, audit.record(spoken_data.INDEX)["splits"][split])
    ensure(spoken_keys.identity(raw) == ref["parts"][split], "Different recording groups")
    for n, x, y in spoken_eval.tasks():
        spoken_report.possible(raw, n, x, y)
    for n, x, y in DIRECTIONS:
        for mode in ("reciprocal", "component"):
            spoken_report.possible(raw, key(mode, n), x, y)
    ensure(meta["metrics"] == overlap_eval.report(raw), "Rank receipt")
    return meta, raw


def load(names, split, pilot=None):
    records, data, rows = {}, {}, []
    for run in names:
        identity = pilot[run]["model"] if pilot and run in pilot else tables.identity(run)
        meta, d = read(run, split, identity)
        if data:
            evidence.exact(next(iter(data.values())), d, spoken_report.ROLES)
        data[run] = d
        records[run] = meta
        for mode, ms in meta["metrics"].items():
            for n, val in ms.items():
                rows.append(
                    dict(
                        model=run,
                        readout=mode,
                        query=n,
                        queries=val["queries"],
                        gallery=val["gallery"],
                        r1=val["recall"][0],
                        r5=val["recall"][1],
                        r10=val["recall"][2],
                        ties=val["tied"],
                    )
                )
    return records, data, rows


def retrieval(data, pair_only, *, draws=contrasts.DRAWS):
    """Paired resampling by photo, holding the three training seeds fixed."""
    anchor = data[name("standard", 0)]
    owner = anchor["owner"]
    for v in (*data.values(), *pair_only.values()):
        evidence.exact(anchor, v, spoken_report.ROLES)
    units = {"images": np.unique(owner), "clips": owner}
    requests = {k: {} for k in units}
    results = {}

    def grid(rule, field):
        runs = pair_only if rule == "two" else data

        def path(i):
            return f"omit_rgb_s{i}" if rule == "two" else name(rule, i)

        return np.stack([spoken_eval.hits(runs[path(i)][field])[:, 0] for i in lock.SEEDS])

    def add(group, title, measure, treatment, control, x, y):
        ensure(x.shape == y.shape == (len(lock.SEEDS), len(units[group])), "Different query sets")
        for seed, a, b in [*zip(lock.SEEDS, x, y, strict=True), ("mean", x.mean(0), y.mean(0))]:
            label = "__".join((title, measure, treatment, control, str(seed)))
            ensure(label not in results, "Duplicate comparison")
            requests[group][label] = contrasts.Pair(a, b, scale=100)
            results[label] = dict(
                kind=title,
                direction=measure,
                first=treatment,
                second=control,
                seed=seed,
                a=100 * float(a.mean()),
                b=100 * float(b.mean()),
            )

    for n, x, y in DIRECTIONS:
        group = "images" if x == "rgb" else "clips"
        d = n.removeprefix("predict_")
        matrix = {(rule, mode): grid(rule, key(mode, n)) for rule in TRAINING for mode in READOUTS}
        base = matrix["standard", "universal"]
        for rule in TRAINING:
            mode = "reciprocal" if rule == "reciprocal" else "universal"
            chosen = matrix[rule, mode]
            spec = rule + "." + mode
            if rule != "standard":
                add(group, "training", d, spec, "standard.universal", chosen, base)
                # Keep the numerical key choice fixed across both fits.
                for tag in READOUTS:
                    add(
                        group,
                        "fixed_key",
                        d,
                        rule + "." + tag,
                        "standard." + tag,
                        matrix[rule, tag],
                        matrix["standard", tag],
                    )
            add(
                group,
                "key",
                d,
                rule + ".reciprocal",
                rule + ".universal",
                matrix[rule, "reciprocal"],
                matrix[rule, "universal"],
            )
            if "rgb" not in (x, y):
                add(group, "spelling", d, spec, "two.universal", chosen, grid("two", n))
            if x != "rgb":
                both = grid(rule, "both_to_" + y)
                add(group, "mixed", d, rule + ".mixed", spec, both, chosen)
                other = next(k for k in spoken_eval.TARGETS if k not in (x, y))
                add(
                    group,
                    "swap",
                    d,
                    rule + ".mixed",
                    rule + ".wrong_" + other,
                    both,
                    grid(rule, "wrong_" + other + "_to_" + y),
                )
    for group, unit in units.items():
        for k, res in contrasts.paired(requests[group], unit, draws=draws).items():
            results[k].update(res)
    return results


def objects():
    shared = None
    records, mains = {}, {}
    for model in (*lock.CONTROL, *lock.FINAL):
        row, main, info = object_report.read(model, "val")
        ensure(shared is None or shared == info, "Unmatched object probe")
        records[model] = row
        mains[model] = main
        shared = info
    weights = object_report.sampling(len(mains[lock.CONTROL[0]][0][0]))
    sample = {k: object_report.resample(v, weights) for k, v in mains.items()}
    changes = {}
    for rule in lock.RULES:
        points = []
        draws = []

        def collect(tag, point, values):
            changes[f"{rule}_{tag}"] = dict(
                change=float(point), ci95=np.quantile(values, [0.025, 0.975]).tolist()
            )

        for seed in lock.SEEDS:
            a, b = name(rule, seed), name("standard", seed)
            point = (
                records[a]["scores"][object_probe.PRIMARY]["map"]
                - records[b]["scores"][object_probe.PRIMARY]["map"]
            )
            values = sample[a] - sample[b]
            collect(seed, point, values)
            points.append(point)
            draws.append(values)
        collect("mean", np.mean(points), np.mean(draws, axis=0))
    return dict(source=shared, records=records, draws=object_report.BOOTSTRAP, vs_standard=changes)


def run(*, write=False, pilot=False):
    registered = lock.run(pilot=pilot)
    screen = load(lock.PILOT, "dev", registered)
    if pilot:
        ensure(not write, "Cannot publish a partial report")
        return {
            n: d["metrics"]["universal"]["predict_text_to_audio"]["recall"][0]
            for n, d in screen[0].items()
        }
    tables.setfile(DEST / "screen.json", screen[0], write)
    tables.setfile(DEST / "screen.csv", tables.csv_text(screen[2]), write)
    names = (*lock.CONTROL, *lock.FINAL)
    for split in ("dev", "val"):
        record, raw, rows = load(names, split)
        tables.setfile(DEST / (split + ".json"), record, write)
        tables.setfile(DEST / (split + ".csv"), tables.csv_text(rows), write)
    pairs = {f"omit_rgb_s{i}": spoken_report.read(f"omit_rgb_s{i}", "val") for i in lock.SEEDS}
    compare = retrieval(raw, {n: d for n, (_, d) in pairs.items()})
    changes = []
    for d in compare.values():
        row = d.copy()
        row["low"], row["high"] = row.pop("ci95")
        changes.append(row)
    summary = dict(
        registration=digest(lock.LOCK),
        draws=contrasts.DRAWS,
        two_sensor={n: m["sha256"] for n, (m, _) in pairs.items()},
        comparisons=compare,
    )
    probe = objects()
    tables.setfile(DEST / "paired.json", summary, write)
    tables.setfile(DEST / "paired.csv", tables.csv_text(changes), write)
    tables.setfile(DEST / "objects.json", probe, write)
    result = {
        k: v
        for k, v in compare.items()
        if v["seed"] == "mean" and v["kind"] == "training" and v["direction"] in PRIMARY
    }
    ensure(len(result) == 8, "Missing primary direction")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--pilot", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
