"""Recount matched validation experiments. Each row must use one model and rule."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .transcript import DOCS, ROOT, TASKS, check, combined, emit, inventory, packet, read, sha

BASIC = {
    "shared_plain_0": ("standard", "unprojected", "feedback", "receding", "short", "bare"),
    "shared_full_0": (
        "open",
        "plain",
        "recent",
        "guide",
        "short",
        "correct",
        "paths",
        "rank",
        "combine",
        "rapid",
    ),
}
NUM = {"plain": 2655791, "full": 2861448, "one": 4502090}
N = 64
KEYS = ("task", "row", "episode", "start")


def reference():
    with (DOCS / "pilot.csv").open() as f:
        ids = [tuple(r[k] for k in KEYS[1:]) for r in csv.DictReader(f) if r["history"] == "cold"]
    check(len(ids) == N * len(TASKS), "Reference validation draws")
    return {t: ids[i * N : (i + 1) * N] for i, t in enumerate(TASKS)}


def variant(stem):
    label = stem.split("_")[1]
    return label if stem.startswith("shared_") else "one"


def verify_methods(design, source, methods):
    for stem, config in design.items():
        entry = source[f"models/shared/{stem}.pt"]
        kind = variant(stem)
        for name in config:
            m = methods[f"{stem}/{name}"]
            check(
                m["ckpt"] == entry["sha256"]
                and m["variant"] == entry["fit"]["variant"]
                and m["seed"] == entry["fit"]["seed"]
                and m["updates"] == entry["fit"]["steps"]
                and m["parameters"] == NUM[kind],
                "Unrecognized method",
            )
            if kind == "plain":
                check(m["schedule"] == name, "Schedule")
            else:
                check(m["commit"] == m["rule"]["span"], "Inconsistent commitment")


def provenance(design, source, keys):
    import torch

    training, meta = {}, {}
    for stem in design:
        key = f"models/shared/{stem}.pt"
        path = Path(key)
        check(sha(path.read_bytes()) == source[key]["sha256"], "Weights")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        kind = variant(stem)
        check(ck["small"] is None and ck["parameters"] == NUM[kind], "Checkpoint")
        check(ck["steps"] == ck["step"] + 1 == (16000 if kind == "one" else 32000), "Update count")
        check(ck["bs"] == (96 if kind == "one" else 128), "Batch size")
        check(ck["seed"] == source[key]["fit"]["seed"] and ck["graph"], "Training configuration")
        for task in TASKS:
            check(
                training.setdefault(task, ck["data"][task]) == ck["data"][task],
                "Training data changed",
            )
        for file, digest in ck["sources"].items():
            if file.startswith("models/"):
                check(digest == keys[file]["sha256"], "Parent")
            else:
                check(digest == sha(Path(file).read_bytes()), "Unmatched training source " + file)
        if kind == "one":
            check(
                ck["pairs"] == 16 and ck["interventions"] == read(DOCS / "paired-training.json"),
                "Pairs",
            )
        meta[stem] = dict(
            sources=ck["sources"],
            parameters=ck["parameters"],
            probes=[row["probe"] for row in ck["history"]] if kind == "one" else None,
        )
    return {"training": training, "models": meta}


def extract(root, source, design):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    methods = {}
    columns = [f"{model}/{name}" for model, rules in design.items() for name in rules]
    writer.writerow((*KEYS, *columns))
    for task in TASKS:
        episodes, scores = None, []
        for label in columns:
            p = Path("development") / label / "cold" / (task + ".json")
            cfg, rows = packet(p, source, root)
            check(
                cfg["task"] == task
                and cfg["seed"] == 42
                and cfg["init"] == 867254
                and not cfg["history"]
                and cfg["n"] == N
                and cfg["batch"] == 8
                and cfg["variant"] == label.split("/")[1],
                "Validation protocol",
            )
            policy = cfg["policy"]
            check(
                methods.setdefault(label, policy) == policy, "Different policy within task mixture"
            )
            ids = [r[:3] for r in rows]
            if episodes is None:
                episodes = ids
            check(episodes == ids, "Unmatched validation inputs")
            scores.append([r[3] for r in rows])
        for ids, hit in zip(episodes, np.array(scores).T, strict=True):
            writer.writerow((task, *ids, *hit))
    return out.getvalue(), methods


def tally(text, methods):
    expected = reference()
    reader = csv.reader(io.StringIO(text))
    check(tuple(next(reader)) == (*KEYS, *methods), "Column assignment")
    all_rows = {k: {} for k in methods}
    for task in TASKS:
        rows = [next(reader) for _ in range(N)]
        check(all(r[0] == task for r in rows) and len({r[2] for r in rows}) == N, "Sources")
        check([tuple(r[1:4]) for r in rows] == expected[task], "Changes to validation draws")
        table = np.array([r[4:] for r in rows], int)
        check(table.shape == (N, len(methods)), "Number of settings")
        for j, name in enumerate(methods):
            all_rows[name][task] = table[:, j]
    check(next(reader, None) is None, "Extra rows")
    return {name: combined(data) for name, data in all_rows.items()}


def run(raw, write, design=BASIC, stage="base", extra=()):
    check(not write or raw, "Write only from raw records")
    csv_file, json_file = (DOCS / (stage + suffix) for suffix in (".csv", ".json"))
    source = inventory("shared-" + stage)
    expected = sum(map(len, design.values())) * len(TASKS)
    check(len(source) == expected + len(design), "Inventory count")
    if raw:
        text, methods = extract(raw, source, design)
        keys = {k: v for entry in extra for k, v in inventory(entry).items()}
        files = provenance(design, source, keys)
    else:
        text, obj = csv_file.read_text(), read(json_file)
        methods, files = obj["policies"], obj["provenance"]
    verify_methods(design, source, methods)
    stats = tally(text, methods)
    check(sum(s["frames"] for s in files["training"].values()) == 1337626, "Frame total")
    info = dict(
        trials=expected * N,
        csv_sha256=sha(text.encode()),
        provenance=files,
        policies=methods,
        scores=stats,
    )
    emit(csv_file, text, write)
    emit(json_file, info, write)
    for name, group in stats.items():
        v = group["all"]
        print(
            name,
            *(group[t]["solved"] for t in TASKS),
            v["by"]["25"],
            v["solved"],
            round(v["capped"], 3),
        )
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, nargs="?", const=ROOT)
    cli.add_argument("--write", action="store_true")
    run(**vars(cli.parse_args()))
