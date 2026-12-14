"""Check paired-caption training controls, scores and paired photo differences."""

from __future__ import annotations

import argparse
import hashlib
import re

from fiber.multimodal import load_checkpoint

from . import (
    audit,
    caption_pairs,
    consolidation_lock,
    continual_lock,
    freeze,
    gallery_memory,
    pair_fit,
    spoken_data,
    spoken_report,
    tables,
)
from .download import digest
from .robot_data import ensure

CODE = "136c6e6dae792b4dff641f6aaaa367ccc576c2df437f8ff77ac2bb7ebf636f99"
ROOT = tables.FOLDER / "paired_descriptions"
LOCK = freeze.ROOT / "paired_descriptions.json"
RUNS = {"pair_" + m: m for m in caption_pairs.MODES}
COMPARISONS = (
    ("fiber", "single"),
    ("fiber", "weighted"),
    ("fiber", "center"),
    ("center", "weighted"),
    ("weighted", "paired"),
    ("paired", "single"),
    ("fiber", "paired"),
)
PHOTO = "predict_audio_to_rgb"
WRITING = "predict_audio_to_text"


def validate(mode, trace):
    row_hash = hashlib.sha256()
    for entry in trace:
        ensure(re.fullmatch("[0-9a-f]{64}", entry["rows"]), "Invalid recording digest")
        row_hash.update(bytes.fromhex(entry["rows"]))
        expected = set() if mode == "single" else {"base"}
        if mode in ("weighted", "center", "fiber"):
            expected.update(("image_term", "sentence_term"))
        if mode in ("center", "fiber"):
            expected.add("center_hit")
        if mode == "fiber":
            expected.add("deviation_hit")
        keys = {"base", "image_term", "sentence_term", "center_hit", "deviation_hit"}
        ensure(keys.intersection(entry) == expected, "Incorrect paired objective")
        if "base" in expected:
            value = (
                entry["base"]
                + 0.5 * entry.get("image_term", 0)
                + 0.25 * entry.get("sentence_term", 0)
            )
            ensure(abs(value - entry["loss"]) < 1e-5, "Weighting changed")
        for key in expected.intersection(("center_hit", "deviation_hit")):
            ensure(0 <= entry[key] <= 1, "Non-probability")
    return row_hash.hexdigest()


def verify(parent, name, mode):
    file = pair_fit.LOG / (name + ".json")
    data = audit.record(file)
    spec = data["config"]
    pack = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=data["checkpoint"])
    ensure(
        parent.info["sha256"] == spec["parent"] and parent.calibration == pack.calibration,
        "Wrong parent or units",
    )
    ensure(
        pack.info == dict(parent.info, sha256=data["checkpoint"], pairs=spec)
        and pack.info["count"] == data["count"] == 4436016,
        "Changed network",
    )
    expected = dict(
        parent=gallery_memory.SHA,
        pairing=mode,
        seed=1101,
        steps=3120,
        lr=0.0001,
        batch=128,
        captions=256,
        probe=64,
        precision="bf16",
        source=digest(spoken_data.INDEX),
    )
    ensure(
        all(spec[k] == v for k, v in expected.items())
        and consolidation_lock.identify(spec["code"]) == CODE,
        "Different schedule or source",
    )
    trace = data["trace"]
    info = continual_lock.schedule(dict(spec, mode="projected"), trace, parent.info["training"])
    rows = validate(mode, trace)
    return dict(model=data["checkpoint"], log=digest(file), rows=rows, config=spec, summary=info)


def register(write):
    parent = load_checkpoint(
        audit.MODELS / (gallery_memory.NAME + ".pt"), sha256=gallery_memory.SHA
    )
    results = {name: verify(parent, name, mode) for name, mode in RUNS.items()}
    main = results["pair_paired"]
    for name, row in results.items():
        ensure(
            row["config"] == dict(main["config"], pairing=RUNS[name]),
            "Unmatched hardware or training",
        )
        ensure((row["rows"] == main["rows"]) == (name != "pair_single"), "Expected matched pairs")
    ensure(len({v["model"] for v in results.values()}) == len(RUNS), "Duplicate training receipts")
    return consolidation_lock.register(results, LOCK, write)


def decision(effects):
    reference = effects["fiber_vs_single"]["recordings"]
    weighted = effects["fiber_vs_weighted"]["recordings"]
    checks = {
        "photo_vs_single": reference[PHOTO],
        "photo_vs_weighted": weighted[PHOTO],
        "transcript_vs_single": reference[WRITING],
    }
    for d in checks.values():
        ensure(d["n"] == 5123 and d["units"] == 1024, "Different sample count")
    passed = all(
        d["ci95"][0] > (-1.0 if key == "transcript_vs_single" else 0.0) for key, d in checks.items()
    )
    return dict(contrasts=checks, passed=passed)


def run(write=False, freeze_only=False):
    audit.start()
    register(write and freeze_only)
    if freeze_only:
        return
    scores = {}
    rows = []
    for name, mode in RUNS.items():
        _, scores[mode] = spoken_report.read(name, "dev")
        outcomes = spoken_report.rows_for(name, "dev", scores[mode])
        rows.extend(outcomes)
        print(
            name,
            {
                r["task"]: round(100 * r["r1"], 3)
                for r in outcomes
                if r["task"].startswith("predict_") and r["subset"] == "all"
            },
            flush=True,
        )
    effects = {a + "_vs_" + b: spoken_report.compare(scores[a], scores[b]) for a, b in COMPARISONS}
    main = decision(effects)
    tables.setfile(ROOT / "dev.csv", tables.csv_text(rows), write)
    tables.setfile(ROOT / "dev.json", dict(decision=main, paired=effects), write)
    print(main, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    run(args.write, args.freeze)
