"""Offline cross-check of released ledgers, training identities, JSON, intervals and CSV.

This small check does not replace the full reconstruction from predictions
in experiments.multimodal.tables. No videos, checkpoints or network needed.
"""

from __future__ import annotations

import math

from . import audit, duplex_check, freeze, parallel_check, protocol, stability, tables
from .robot_data import ensure

# Only completed studies belong here. A fit can be registered before reporting.
RELEASED = (
    "size",
    "shared",
    "refinement",
    "ordered",
    "limits",
    "temporal",
    "adaptive",
    "practice",
    "scale",
    "paths",
    "sphere",
    "continual",
    "caption_scale",
    "integration",
)


def inventory():
    root = audit.PAPER.parent / "artifacts"
    files = {}
    for path in sorted(root.glob("multimodal*.json")):
        items = audit.record(path)["files"]
        ensure(not (files.keys() & items.keys()), "Overlapping evidence")
        files.update({k: v["sha256"] for k, v in items.items()})
    return files


def ledger(index, key, item, model=None):
    sha = item["sha256"] if "sha256" in item else item["file"]
    ensure(index["results/multimodal/" + key + ".npz"] == sha, "Different ledger " + key)
    if model:
        ensure(item["model"] == model, "Not the declared checkpoint")


def panel(index, name, part, record, sha):
    ensure(record["model"] == sha, "Changed identity")
    for source, p in record["panel"].items():
        split = p["predictions"]["split"]
        for section, field in (("eval", "predictions"), ("recall", "embedding")):
            result = p[field]
            ensure(result["source"] == source and result["split"] == split, "Different sample")
            ensure(result["data"] == audit.pack_hash(source, split), "Source changed")
            ledger(index, f"{section}/{name}/{split}/{source}", result, sha)
        if "regression" in p:
            ledger(index, f"ridge/{split}/{source}", p["regression"])
        if "controls" in p:
            ledger(index, "contact/" + split, p["controls"])
    if part != "extra":
        ledger(index, f"voice/{name}/{part}", record["voice"], sha)
        ledger(index, f"listening/{name}/{part}", record["early"], sha)
        ledger(index, f"synchrony/{name}/{part}", record["synchrony"]["record"], sha)
        ensure(
            record["voice"]["world"] == index[f"results/multimodal/rooms/{part}.npz"],
            "Rooms changed",
        )
        voice = record["voice"]
        for k, v in voice["stats"].items():
            ensure(v["total"] == v["opening"] + v["crossing"] <= voice["decisions"], k)
            ensure(v["all_four"] <= v["both"] <= voice["groups"], k)
    split = "watch" if part == "extra" else part
    ledger(index, f"inertial/{name}/{split}", record["phone"], sha)
    ensure(
        record["phone"]["linear"] == index["results/multimodal/inertial/linear.npz"],
        "Controls changed",
    )


def intervals(x):
    if not isinstance(x, dict):
        return
    if "ci95" in x:
        lo, hi = x["ci95"]
        ensure(
            math.isfinite(lo) and math.isfinite(hi) and lo <= hi and math.isfinite(x["difference"]),
            "Invalid interval",
        )
        if "units" in x:
            ensure(0 < x["units"] <= x["n"], "Unit count")
            ensure(x["higher"] + x["lower"] + x["ties"] == x["units"], "Counts")
    else:
        for entry in x.values():
            intervals(entry)


def study(which, index):
    fits = tables.NAMES[which]
    frozen = audit.record(freeze.ROOT / (which + ".json"))
    order = which if which in ("refinement", "continual", "practice", "adaptive") else "train"
    if which == "caption_scale":
        order = "continual"
    records = frozen.get("models", frozen)
    if which == "integration":
        order = "adaptive"
        stages = ("integration", "refinement", "refinement", "adaptive")
        ensure(
            tuple(records) == tuple(n for k in fits for n in tables.joint_lock.names(k)),
            "Missing joint fit",
        )
        for k in fits:
            for n, stage in zip(tables.joint_lock.names(k), stages, strict=True):
                ensure(
                    records[n]["model"] == index[f"models/multimodal/{n}.pt"]
                    and records[n]["log"] == index[f"results/multimodal/{stage}/{n}.json"],
                    "Joint ancestry mismatch",
                )
        records = {n: records[n] for n in fits}
    ensure(tuple(records) == fits, "Missing or reordered models")
    rows = []
    for name in fits:
        summary = tables.read(name)
        sha = summary["model"]
        ensure(sha == index[f"models/multimodal/{name}.pt"], "Unreleased model")
        key = "train" if order == "train" else "log"
        ensure(
            records[name][key] == index[f"results/multimodal/{order}/{name}.json"],
            "Training log changed",
        )
        for part in tables.PARTS:
            data = summary["results"][part]
            panel(index, name, part, data, sha)
            values = tables.short(data)
            ensure(
                values == summary["brief"][part] and all(math.isfinite(v) for v in values.values()),
                "Inconsistent summaries",
            )
            rows.append(dict(name=name, part=part, **values))
            intervals(data["controls"])
        for ref in tables.partners(name):
            pair = audit.record(tables.FOLDER / "paired" / (name + "_vs_" + ref + ".json"))
            ensure(
                pair["first"] == name
                and pair["second"] == ref
                and pair["first_sha"] == sha
                and pair["second_sha"] == tables.identity(ref),
                "Wrong matched comparison",
            )
            intervals(pair)
    tables.setfile(tables.FOLDER / (which + ".csv"), tables.csv_text(rows), False)
    if which in ("shared", "continual", "temporal", "paths", "sphere", "integration"):
        names = fits[:3]
        values = tables.variation([tables.read(k)["brief"] for k in names])
        tables.setfile(
            tables.FOLDER / (which + "_seeds.json"), dict(names=names, metrics=values), False
        )
    if which in ("adaptive", "integration"):
        receipt = records[fits[0]]["prior"]
        ensure(
            receipt["model"] == index["models/multimodal/scalar_dynamics.pt"]
            and receipt["log"] == index["results/multimodal/prior/scalar_dynamics.json"],
            "Changed scalar prior",
        )
    if which in stability.GROUPS:
        stability.check(which)
    return len(fits)


def unfamiliar_sensors(index):
    """Relate each date-blocked comparison to the original data and released weights."""
    from . import outside_data, outside_report, outside_scalar, prior

    data = audit.record(outside_data.INDEX)
    rows = []
    for split in ("dev", "test"):
        for kind in outside_data.INTERVAL:
            result = audit.record(outside_report.OUTPUT / (split + "_" + kind + ".json"))
            keys = {k for k, d in data.items() if d["kind"] == kind}
            ensure(
                keys == result["records"].keys() == result["stations"].keys(), "Station enrollment"
            )
            for station in keys:
                notes = result["records"][station]
                ensure(tuple(notes) == (*outside_report.MODELS, prior.NAME), "Forecast models")
                for name, rec in notes.items():
                    path = f"results/multimodal/outside/{name}/{split}/{station}"
                    ident = outside_scalar.IDENTITY if name == prior.NAME else tables.identity(name)
                    ensure(
                        rec["model"] == ident
                        and rec["ledger"] == index[path + ".npz"]
                        and rec["record"] == index[path + ".json"],
                        "Changed forecast ledger",
                    )
            ensure(
                result["horizons"] == [1, 4, 8] and result["draws"] == outside_report.DRAWS,
                "Forecast protocol",
            )
            sites = result["stations"]
            n = sum(s["origins"] for s in sites.values())
            for method, metrics in result["rmse"].items():
                ensure(
                    all(
                        0 <= x < math.inf
                        and abs(x - sum(s["rmse"][method][j] for s in sites.values()) / len(sites))
                        < 1e-10
                        for j, x in enumerate(metrics)
                    ),
                    "Different station weight",
                )
                rows.append(
                    dict(
                        split=split,
                        source=kind,
                        origins=n,
                        method=method,
                        step1=metrics[0],
                        step4=metrics[1],
                        step8=metrics[2],
                    )
                )
            for a, b in outside_report.comparisons(outside_report.MODELS):
                estimate = result["paired"][a + " minus " + b]
                for i in range(3):
                    exact = result["rmse"][a][i] - result["rmse"][b][i]
                    ensure(
                        abs(estimate["change"][i] - exact) < 1e-10
                        and estimate["low"][i] <= estimate["high"][i],
                        "Pair mismatch",
                    )
    tables.setfile(outside_report.OUTPUT / "forecast.csv", tables.csv_text(rows), False)


def main():
    protocol.check()
    index = inventory()
    parallel_check.verify(index)
    duplex_check.verify(index)
    unfamiliar_sensors(index)
    fits = sum(study(w, index) for w in RELEASED)
    for group in ("temporal", "paths", "sphere", "continual", "integration"):
        external = audit.record(tables.FOLDER / ("external_" + group + ".json"))
        ensure(tuple(external["models"]) == tables.NAMES[group][:3], "External fit set")
        for (name, r), base in zip(external["models"].items(), tables.REPEATS, strict=True):
            ensure(
                r["model"] == tables.identity(name)
                and r["parent"] == base
                and r["parent_sha"] == tables.identity(base)
                and r["source"] == index[f"results/multimodal/external/{name}.npz"],
                "Changed external comparison",
            )
            intervals(r["comparisons"])
            intervals(r["paired"])
    for name, r in audit.record(tables.FOLDER / "external.json")["models"].items():
        ensure(
            r["model"] == tables.identity(name)
            and r["source"] == index[f"results/multimodal/external/{name}.npz"],
            "Different external inputs",
        )
        intervals(r["comparisons"])
    print(
        "Verified",
        fits,
        "frozen models and",
        len(RELEASED),
        "studies against the release manifests",
    )


if __name__ == "__main__":
    main()
