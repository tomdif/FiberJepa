"""Prespecify one deployment fit and an independent sensitivity set without scoring a test case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import audit, speech_world, streams, train
from .download import digest
from .robot_data import ensure

PRIMARY = "unified_s0"
REPEATS = ("unified_s42", "unified_s3072")
MEAN = "unified_net0"
ORDERED = ("unified_raw0", "unified_cos0", "unified_area0")
SCALING = ("joint_micro", "joint_small", "joint_base", "joint_net")
FINAL = (PRIMARY, *REPEATS, MEAN, *ORDERED, *SCALING)
SCRIPTS = (
    "evaluate",
    "recall",
    "synchrony",
    "listening",
    "speech_world",
    "speech_control",
    "inertial_eval",
    "contact_controls",
    "ridge",
)
PATH = audit.PAPER / "protocol.json"


def designs():
    seen = set()
    record = {}
    for split in ("dev", "test"):
        starts = []
        layouts = []
        keep = []
        for i, (axis, side, p, d, _, _) in enumerate(speech_world.design(split)):
            k = (axis, side, *p)
            layout = (*k, *d)
            if k not in seen and k not in starts:
                keep.append(i)
            starts.append(k)
            layouts.append(layout)
        record[split] = dict(
            total=len(starts),
            starts=len(set(starts)),
            layouts=len(set(layouts)),
            shared_starts=len(set(starts) & seen),
            first_new_start=keep,
        )
        seen.update(starts)
    return record


def recipe(name):
    ten = name in SCALING
    base = name == "joint_base"
    coordinates = {
        "unified_raw0": "raw",
        "unified_area0": "raw_area",
        "unified_cos0": "cosine",
    }.get(name, "fiber")
    return dict(
        seed={"unified_s42": 42, "unified_s3072": 3072}.get(name, 0),
        steps=24576 if ten else 26624,
        size="base" if base else "micro" if name == "joint_micro" else "small",
        bs=128,
        lr=0.0003 if base else 0.0004,
        clip=1.0,
        reciprocal=True,
        mapped=not ten,
        domains=[k for k in streams.ALL if not ten or k != "wisdm"] + ["explore"],
        aggregate=name in (MEAN, "joint_net"),
        coordinates=coordinates,
    )


def design():
    inputs = {
        name: {k: v["sha256"] for k, v in audit.record(streams.DATA / name / "index.json").items()}
        for name in (*streams.ALL, "explore")
    }
    files = {name: digest(Path("experiments/multimodal") / (name + ".py")) for name in SCRIPTS}
    return dict(
        primary=PRIMARY,
        checks={k: recipe(k) for k in FINAL},
        data=inputs,
        evaluators=files,
        rooms=designs(),
        reference_source=train.source_hashes(),
    )


def check():
    r = design()
    fixed = audit.record(PATH)
    for key in ("primary", "checks", "data", "evaluators", "rooms"):
        ensure(r[key] == fixed[key], "Changed protocol " + key)
    return fixed


def check_fit(name):
    record = audit.record(audit.ROOT / "train" / (name + ".json"))
    meta = record["training"]
    plan = audit.record(PATH)["checks"][name]
    cfg = meta["config"]
    for k, v in plan.items():
        if k == "domains":
            ensure(set(meta["training"]) == set(v), "Source membership")
        elif k == "coordinates":
            ensure(cfg.get("coordinates", "fiber") == v, "Wrong action coordinates")
        elif k == "aggregate":
            ensure(cfg["aggregate"] == v, "Wrong order control")
        else:
            ensure(
                meta.get(k, {"clip": 1.0, "mapped": False}.get(k)) == v,
                "Changed training option " + k,
            )
    ensure(
        all(cfg[k] for k in ("stereo", "motion", "response")) and meta["precision"] == "bf16",
        "Architecture",
    )
    if name in (PRIMARY, *REPEATS, MEAN):
        ensure(
            meta["sources"] == audit.record(PATH)["reference_source"], "Training sources changed"
        )
    return record["checkpoint"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--fits", nargs="+", choices=FINAL)
    a = parser.parse_args()
    if a.write:
        with PATH.open("x") as f:
            f.write(json.dumps(design(), indent=2, allow_nan=False) + "\n")
    original = check()
    for name in a.fits or []:
        print(name, check_fit(name))
    print(
        "Deployment",
        original["primary"],
        "held-out sensitivity starts",
        len(original["rooms"]["test"]["first_new_start"]),
    )
