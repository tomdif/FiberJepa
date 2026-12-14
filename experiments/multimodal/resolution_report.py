"""Re-score the learned geometry, preserving ties and grouping whole photographs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import aspect_report as aspect
from . import (
    audit,
    contrasts,
    evidence,
    resolution_eval,
    spoken_data,
    spoken_eval,
    spoken_keys,
    spoken_report,
    tables,
)
from . import resolution_lock as lock
from .download import digest
from .robot_data import ensure

DEST = tables.FOLDER / "resolution"


def read(name, split, mode, identity):
    path = audit.ROOT / "resolution" / name / f"{split}_{mode}.npz"
    meta, d = audit.checked(path, identity)
    ref = audit.record(spoken_keys.INDEX)
    ensure(
        meta["split"] == split
        and meta["source"] == ref["source"] == digest(spoken_data.INDEX)
        and meta["readout"] == mode
        and meta["parameters"] == 4444208
        and meta["batch"] == 256
        and meta["block"] == 512
        and meta["ks"] == list(spoken_eval.K)
        and meta["evaluator"] == digest(Path(resolution_eval.__file__))
        and meta["scoring"] == digest(Path(spoken_eval.__file__))
        and meta["metric"] == digest(Path(lock.resolution.__file__)),
        "Different scoring settings",
    )
    spoken_report.grouping(d, audit.record(spoken_data.INDEX)["splits"][split])
    ensure(spoken_keys.identity(d) == ref["parts"][split], "Different owners or phrases")
    for field, x, y in spoken_eval.tasks():
        spoken_report.possible(d, field, x, y)
    ensure(meta["metrics"] == spoken_eval.report(d), "Different ranks")
    return meta, d


def load(names, split, verified):
    data = {}
    records = {}
    rows = []
    for name in names:
        prior = None
        for mode in resolution_eval.READOUTS:
            meta, d = read(name, split, mode, verified[name]["model"])
            if prior is not None:
                evidence.exact(prior, d, spoken_report.ROLES)
                for field, x, y in spoken_eval.tasks():
                    if "rgb" not in (x, y):
                        np.testing.assert_array_equal(prior[field], d[field])
            prior = d
            records[name + "." + mode] = meta
            data[name, mode] = d
            for field, v in meta["metrics"].items():
                rows.append(
                    dict(
                        model=name,
                        readout=mode,
                        query=field,
                        queries=v["queries"],
                        gallery=v["gallery"],
                        r1=v["recall"][0],
                        r5=v["recall"][1],
                        r10=v["recall"][2],
                        ties=v["tied"],
                    )
                )
    return records, data, rows


def paired(raw, controls, pairs, draws=contrasts.DRAWS):
    anchor = next(iter(raw.values()))
    for d in (*raw.values(), *controls.values(), *pairs.values()):
        evidence.exact(anchor, d, spoken_report.ROLES)
    jobs = {"photos": {}, "audio": {}}
    out = {}

    def get(rule, key):
        method = "universal"
        if rule in ("learned", "identity"):
            data = [raw[f"scene_projection_s{i}", rule] for i in lock.SEEDS]
        elif rule == "two":
            data = [pairs[f"omit_rgb_s{i}"] for i in lock.SEEDS]
        else:
            data = [controls[aspect.name(rule, i)] for i in lock.SEEDS]
            if rule == "reciprocal":
                method = "reciprocal"
        field = aspect.key(method, key)
        return np.stack([spoken_eval.hits(d[field])[:, 0] for d in data])

    def compare(group, method, task, a, b, va, vb):
        for seed, x, y in [*zip(lock.SEEDS, va, vb, strict=True), ("mean", va.mean(0), vb.mean(0))]:
            label = "__".join((method, task, a, b, str(seed)))
            ensure(label not in out, "Duplicate query")
            jobs[group][label] = contrasts.Pair(x, y, scale=100)
            out[label] = dict(
                kind=method,
                direction=task,
                first=a,
                second=b,
                seed=seed,
                a=100 * float(x.mean()),
                b=100 * float(y.mean()),
            )

    for field, x, y in aspect.DIRECTIONS:
        group = "photos" if x == "rgb" else "audio"
        task = field.removeprefix("predict_")
        learned = get("learned", field)
        for arm in ("standard", "directed", "reciprocal", "identity"):
            compare(group, "retrieval", task, "learned", arm, learned, get(arm, field))
        if "rgb" not in (x, y):
            compare(group, "wording", task, "learned", "two", learned, get("two", field))
        if x != "rgb":
            both = get("learned", "both_to_" + y)
            other = next(k for k in spoken_eval.TARGETS if k not in (x, y))
            compare(group, "mixed", task, "both", "learned", both, learned)
            compare(
                group,
                "swap",
                task,
                "both",
                "wrong_" + other,
                both,
                get("learned", "wrong_" + other + "_to_" + y),
            )
    for group, tasks in jobs.items():
        units = np.unique(anchor["owner"]) if group == "photos" else anchor["owner"]
        for k, v in contrasts.paired(tasks, units, draws=draws).items():
            out[k].update(v)
    return out


def run(write=False, pilot=False):
    selected = (*lock.FOCUS, *lock.SHORT)
    verified = lock.run(selected if pilot else lock.ALL)
    f, _, first = aspect.load(lock.FOCUS, "dev", verified)
    v, _, second = load(lock.SHORT, "dev", verified)
    records = {**f, **v}
    rows = first + second
    tables.setfile(DEST / "screen.csv", tables.csv_text(rows), write)
    tables.setfile(DEST / "screen.json", records, write)
    if pilot:
        return {
            m: round(
                100
                * next(
                    r["r1"]
                    for r in rows
                    if r["model"] == m
                    and r["readout"] in ("universal", "learned")
                    and r["query"] == "predict_audio_to_text"
                ),
                3,
            )
            for m in selected
        }
    for part in ("dev", "val"):
        records, raw, rows = load(lock.FINAL, part, verified)
        tables.setfile(DEST / (part + ".json"), records, write)
        tables.setfile(DEST / (part + ".csv"), tables.csv_text(rows), write)
    names = (*aspect.lock.CONTROL, *aspect.lock.FINAL)
    meta, c, _ = aspect.load(names, "val")
    pairs = {f"omit_rgb_s{i}": spoken_report.read(f"omit_rgb_s{i}", "val") for i in lock.SEEDS}
    result = paired(raw, c, {k: d for k, (_, d) in pairs.items()})
    out = dict(
        lock=digest(lock.LOCK),
        draws=contrasts.DRAWS,
        controls={k: v["sha256"] for k, v in meta.items()},
        pair_only={k: m["sha256"] for k, (m, _) in pairs.items()},
        comparisons=result,
    )
    table = []
    for entry in result.values():
        row = entry.copy()
        row["low"], row["high"] = row.pop("ci95")
        table.append(row)
    tables.setfile(DEST / "paired.json", out, write)
    tables.setfile(DEST / "paired.csv", tables.csv_text(table), write)
    return {k: v for k, v in result.items() if v["seed"] == "mean" and v["second"] == "standard"}


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    q.add_argument("--pilot", action="store_true")
    print(run(**vars(q.parse_args())))
