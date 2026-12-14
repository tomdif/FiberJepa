"""Build auditable multi-sensor score tables from the declared fits and per-case ledgers."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from . import (
    adaptive_lock,
    audit,
    caption_scale_lock,
    consolidation_lock,
    continual_lock,
    contrasts,
    cria,
    evidence,
    freeze,
    integration_lock,
    joint_lock,
    practice_lock,
    protocol,
    refinement_lock,
    scores,
    streams,
)
from .download import digest
from .robot_data import ensure

PARTS = ("dev", "test", "extra")
FOLDER = audit.PAPER / "scores"
BASE = protocol.PRIMARY
NAMES = {
    **freeze.GROUPS,
    "adaptive": (adaptive_lock.PRIMARY,),
    "integration": tuple(joint_lock.RUNS),
    "continual": tuple(continual_lock.RUNS),
    "caption_scale": tuple(caption_scale_lock.RUNS),
    "practice": tuple(practice_lock.RUNS),
    "refinement": tuple(f"precision{i}_{m}" for i in (10, 11) for m in ("local", "latent")),
}
REPEATS = (BASE, *protocol.REPEATS)


def identity(name):
    if name.startswith(("aspect_", "screen_")):
        return audit.record(freeze.ROOT / "aspects.json")[name]["model"]
    if name.startswith("pair_"):
        return audit.record(freeze.ROOT / "paired_descriptions.json")[name]["model"]
    if name.startswith("omit_"):
        return audit.record(freeze.ROOT / "teaching.json")[name]["model"]
    if name.startswith(("integrated_", "correction13_", "fiber13_")):
        return audit.record(joint_lock.LOCK)[name]["model"]
    if name in caption_scale_lock.RUNS:
        return audit.record(caption_scale_lock.LOCK)[name]["model"]
    if name == adaptive_lock.PRIMARY:
        return audit.record(adaptive_lock.LOCK)[name]["model"]
    if name == consolidation_lock.ORIGIN:
        return consolidation_lock.PARTIAL
    if name in integration_lock.FOLLOWUP:
        return audit.record(integration_lock.NEXT)[name]["model"]
    if name in integration_lock.PILOTS:
        return audit.record(integration_lock.LOCK)[name]["model"]
    if name in consolidation_lock.PILOTS:
        return audit.record(consolidation_lock.PILOT_PATH)[name]["model"]
    if name in practice_lock.RUNS:
        return audit.record(practice_lock.LOCK)[name]["model"]
    if name in NAMES["refinement"]:
        return audit.record(freeze.ROOT / "refinement.json")[name]["model"]
    if name.startswith("shared12_"):
        return audit.record(freeze.ROOT / "continual.json")[name]["model"]
    return freeze.lookup(name)["model"]


def rates(d, key, mask):
    x = d[key][mask]
    return dict(n=len(x), correct=int((x == 1).sum()), rate=float((x == 1).mean()))


def language(source, part, d):
    folder = streams.DATA / source
    words = audit.record(folder / "labels.json")
    labels = audit.record(folder / "index.json")[part].get("classes", list(range(len(words))))
    ensure(np.array_equal(np.unique(d["label"]), np.arange(len(labels))), "Unknown label")
    keys = [k for k in d if k == "rank" or k.endswith("_rank")]
    for k in keys:
        expected = np.asarray(labels)[d["label"]] if k == "open_rank" else d["label"]
        v = d[k.removesuffix("rank") + "prediction"]
        n = len(words) if k == "open_rank" else len(labels)
        ensure(
            ((v >= 0) & (v < n) & (d[k] >= 1) & (d[k] <= n)).all()
            and np.array_equal(v == expected, d[k] == 1),
            "Reported class",
        )
    result = dict(
        classes={
            words[z]: {k: rates(d, k, d["label"] == i) for k in keys} for i, z in enumerate(labels)
        }
    )
    if source == "speech":
        result["speakers"] = [rates(d, "rank", d["cluster"] == s) for s in np.unique(d["cluster"])]
    return result


def contact(data, split):
    registry = sorted(cria.catalog(Path(".")))
    keys = np.array([s for s, _ in registry])
    meta = audit.record(streams.DATA / "cria" / "index.json")[split]
    ensure(set(data["cluster"]) <= set(meta["episodes"]), "Unregistered contact episode")
    labels = keys[data["cluster"]]
    ensure(set(labels) == set(meta["tasks"]), "Missing manipulation tasks")
    out = {}
    for t in np.unique(labels):
        mask = labels == t
        out[str(t)] = dict(
            episodes=len(np.unique(data["cluster"][mask])),
            windows=int(mask.sum()),
            **{k: float(data[k][mask].mean(dtype=np.float64)) for k in data if k.endswith("_cm")},
        )
    return out


def phone(data):
    words = audit.record(streams.DATA / "wisdm" / "labels.json")
    rows = {}
    for group in ("label", "participant"):
        out = {}
        for i, k in enumerate(np.unique(data[group])):
            mask = data[group] == k
            y = data["label"][mask]
            key = words[k] if group == "label" else str(i + 1)
            out[key] = dict(windows=len(y))
            for name, v in data.items():
                if name.endswith("_prediction"):
                    out[key][name] = float((v[mask] == y).mean())
                if name.endswith("_error"):
                    out[key][name] = np.sqrt(v[mask].astype(float).mean(0)).tolist()
        rows[group] = out
    return rows


def details(name, report):
    for source, field in report["panel"].items():
        split = field["predictions"]["split"]
        if source not in ("cria", "libero", "speech"):
            continue
        d = audit.panel(name, source, split, report["model"])[1]
        field["breakdown"] = contact(d, split) if source == "cria" else language(source, split, d)
    p = report["phone"]
    data = evidence.wearable(name, p["split"], p["trained_on_phone"])[1]
    p["breakdown"] = phone(data)
    return report


def short(report):
    row = scores.compact(report)
    for source, item in report["panel"].items():
        fields = item["predictions"]
        if source in ("speech", "wisdm"):
            continue
        metrics = fields["metrics"]
        for k in ("all_state", "all_touch", "persist_state"):
            if k in metrics:
                row[source + "_" + k + "_h8"] = metrics[k][-1]
        if "regression" in item:
            row[source + "_ridge_h8"] = item["regression"]["metrics"]["linear_state"][-1]
        if source == "cria":
            row["ridge_cm"] = item["regression"]["metrics"]["linear_cm"]
            row["passive_ridge_cm"] = item["controls"]["metrics"]["passive_cm"]
        if "get_all_state" in metrics:
            row[source + "_retrieve"] = metrics["get_all_state"]
            row[source + "_copy"] = metrics["get_current_state"]
            row[source + "_rank"] = fields["rank"]["z_all_state"]
    return row


def load(name, split):
    model = identity(name)
    ensure(model == digest(audit.MODELS / (name + ".pt")), "Different weights")
    sources = streams.STANDARD if name.startswith(("precision10_", "joint_")) else streams.ALL
    obj = scores.sheet(name, model, split, sources)
    return details(name, obj)


def setfile(path, content, write):
    if isinstance(content, str):
        if write:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(content)
        ensure(path.read_text() == content, "Changed table " + str(path))
        return
    value = json.dumps(content, allow_nan=False, indent=2) + "\n"
    if write:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(value)

    # Small roundoff differences in aggregate metrics may occur on another host.
    def match(x, y):
        if isinstance(x, dict):
            return (
                isinstance(y, dict)
                and x.keys() == y.keys()
                and all(match(v, y[k]) for k, v in x.items())
            )
        if isinstance(x, list):
            return (
                isinstance(y, list)
                and len(x) == len(y)
                and all(match(i, j) for i, j in zip(x, y, strict=True))
            )
        if isinstance(x, float):
            return isinstance(y, (int, float)) and abs(x - y) <= 1e-10
        return x == y

    ensure(match(json.loads(value), audit.record(path)), "Changed metrics " + str(path))


def csv_text(rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in row.items()})
    return buf.getvalue()


def fit(name, write=False):
    brief = {}
    rows = {}
    for part in PARTS:
        d = load(name, part)
        rows[part] = d
        brief[part] = short(d)
        d["controls"] = contrasts.compare((name, d))
    result = dict(name=name, model=identity(name), brief=brief, results=rows)
    setfile(FOLDER / (name + ".json"), result, write)
    return result


def partners(name):
    if name in joint_lock.RUNS:
        job = joint_lock.RUNS[name]
        other = [] if name == joint_lock.PRIMARY else [joint_lock.PRIMARY]
        return [f"unified_s{job.seed}", job.parent, *other]
    if name in caption_scale_lock.RUNS:
        return [caption_scale_lock.RUNS[name][0], caption_scale_lock.REFERENCE]
    if name == adaptive_lock.PRIMARY:
        return [BASE, adaptive_lock.PARENT]
    if name in practice_lock.RUNS:
        return [BASE] + ([] if name == practice_lock.PRIMARY else [practice_lock.PRIMARY])
    if name.startswith("joint_"):
        return [] if name == "joint_small" else ["joint_small"]
    if name.startswith("precision"):
        names = [refinement_lock.PARENTS[int(name[9:11])]]
        if name.endswith("latent"):
            names.append(name.replace("latent", "local"))
        return names
    if name.startswith("shared12_"):
        label = name.removeprefix("shared12_")
        primary = "shared12_s0"
        seniors = "unified_" + label if label in ("s42", "s3072") else BASE
        return [seniors] + ([] if primary == name else [primary])
    if name in freeze.SPHERE:
        return [name.replace("sphere_", "unified_")] + (
            ["sphere_mix0"] if name == "sphere_s0" else []
        )
    if name in freeze.PATHS:
        return [name.replace("path_", "unified_")] + (["path_end0"] if name == "path_s0" else [])
    if name == "path_end0":
        return [BASE]
    if name in freeze.TEMPORAL:
        return [name.replace("temporal_", "unified_")]
    if name == BASE:
        return ["joint_small"]
    if name in NAMES["scale"]:
        return ["unified_s42"]
    if name == "unified_area0":
        return [BASE, "unified_raw0"]
    if name == "unified_cos0":
        return [BASE, "unified_raw0"]
    return [BASE]


def read(name):
    r = audit.record(FOLDER / (name + ".json"))
    ensure(r["name"] == name and r["model"] == identity(name), "Not the declared model")
    return r


def intervals(name, alt, write=False):
    x, y = read(name), read(alt)
    result = dict(first=name, second=alt, first_sha=x["model"], second_sha=y["model"])
    for part in ("test", "extra"):
        result[part] = contrasts.compare((name, x["results"][part]), (alt, y["results"][part]))
    setfile(FOLDER / "paired" / (name + "_vs_" + alt + ".json"), result, write)
    return result


def variation(summary):
    out = {}
    for part in PARTS:
        scores = [d[part] for d in summary]
        ensure(all(set(s) == set(scores[0]) for s in scores), "Unmatched score series")
        out[part] = {}
        for key in scores[0]:
            series = [s[key] for s in scores]
            out[part][key] = dict(
                values=series, mean=float(np.mean(series)), min=min(series), max=max(series)
            )
    return out


def group(which, names, write=False):
    audit.start()
    protocol.check()
    if which in freeze.GROUPS:
        freeze.run(which)
    elif which == "integration":
        joint_lock.run()
    elif which == "adaptive":
        adaptive_lock.run()
    elif which == "refinement":
        refinement_lock.run()
    elif which == "caption_scale":
        caption_scale_lock.run()
    elif which == "continual":
        continual_lock.run()
    elif which == "practice":
        practice_lock.run()
    brief = {}
    for k in names:
        print("Recomputing", k, flush=True)
        brief[k] = fit(k, write)["brief"]
    for k in names:
        for alt in partners(k):
            print("Comparing", k, alt, flush=True)
            intervals(k, alt, write)
    rows = [dict(name=k, part=s, **brief[k][s]) for k in names for s in PARTS]
    setfile(FOLDER / (which + ".csv"), csv_text(rows), write)
    if which in ("shared", "continual", "temporal", "paths", "sphere", "integration"):
        seeds = {
            "shared": REPEATS,
            "integration": tuple(joint_lock.RUNS)[:3],
            "sphere": freeze.SPHERE,
            "paths": freeze.PATHS,
            "temporal": freeze.TEMPORAL,
            "continual": ("shared12_s0", "shared12_s42", "shared12_s3072"),
        }[which]
        result = dict(names=seeds, metrics=variation([brief[k] for k in seeds]))
        setfile(FOLDER / (which + "_seeds.json"), result, write)
    return brief


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=NAMES)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    group(a.group, NAMES[a.group], a.write)
