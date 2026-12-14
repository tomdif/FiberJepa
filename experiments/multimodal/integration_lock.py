"""Validate joint continuation runs and their complete, paired training schedules."""

import argparse
import math
from dataclasses import asdict, replace

from fiber.multimodal import load_checkpoint

from . import (
    audit,
    bridge,
    bridge_data,
    bridge_mix,
    consolidate,
    consolidation_lock,
    continual_lock,
    freeze,
    integrate,
    narration_train,
    practice_lock,
    spoken,
    spoken_data,
    train,
)
from .download import digest
from .robot_data import ensure

CODE = "65bfc0960e35327712f1ffc06eb7084f1682c89dfd31075c852cab9bef0e253f"
PILOTS = {"ground_" + m: m for m in ("plain", "grouped", "future")}
LOCK = freeze.ROOT / "grounding.json"
FOLLOWUP = {"ground_" + m: m for m in bridge_mix.FOLLOWUP}
NEXT = freeze.ROOT / "grounding_followup.json"
SECOND = "c0fb74aec012b627fa98b50de00a7c1311c598276c1455101a0b659430e55e8a"


def schedule(spec, trace, sources):
    n = spec["steps"]
    old = train.order(spec["seed"] + 421541, n, list(sources))
    aux = consolidate.goal_at(spec)
    ensure(len(trace) == n, "Incomplete stage")
    directions = {a + "_to_" + b for a in spoken.MODALITIES for b in spoken.MODALITIES if a != b}
    active = spec["pairing"] != "none"
    future = spec["pairing"] == "future" or spec["pairing"] in bridge_mix.FOLLOWUP
    narrated = spec["pairing"] in bridge_mix.NARRATED
    for i, (row, previous, goal) in enumerate(zip(trace, old, aux, strict=True)):
        j = i + 1
        ensure(
            row["step"] == j
            and (row["source"], row["secondary"]) == previous
            and (row["practice"], row["distance"]) == goal,
            "Mismatched sources or dates",
        )
        ensure(abs(row["lr"] - train.schedule(i, n, spec["lr"])) < 1e-12, "Learning rate")
        ensure(
            all(math.isfinite(v) for v in row.values() if isinstance(v, (int, float))),
            "Nonfinite reading",
        )
        probe = j % spec["probe"] == 0 or j in (1, 16, n)
        ensure(("relative_update" in row) == probe, "Update probes changed")
        caption = i % 2 == 0
        required = (
            directions | {"joint_to_" + spoken.MODALITIES[(i // 2) % 3]} if caption else set()
        )
        ensure(
            {k for k in row if "_to_" in k} == required and all(0 <= row[k] <= 1 for k in required),
            "Caption schedule",
        )
        ensure(
            ("goal_loss" in row) == (goal[0] is not None)
            and ("loss" in row) == caption
            and ("word_loss" in row) == (caption and spec["mode"] != "plain")
            and ("demonstration" in row) == active
            and ("anticipation" in row) == future,
            "Unexpected supervision",
        )
        for tag, used in (("goal", goal[0] is not None), ("caption", caption), ("clip", active)):
            ensure((tag + "_cosine" in row) == used, "Gradient schedule")
            if used:
                ensure(
                    0 <= row[tag + "_preclip"] <= 2.001
                    and abs(row[tag + "_cosine"]) <= 1.001
                    and row[tag + "_input"] >= 0
                    and row[tag + "_norm"] >= 0,
                    "Gradient diagnostic",
                )
        if active:
            ensure(("heard" in row) == narrated, "Speech objective changed")
            if narrated:
                ensure(
                    row["voiced"] == 0.5
                    and all(
                        0 <= row[k] <= 1
                        for k in ("heard_text", "heard_scene", "word_audio", "motion_audio")
                    )
                    and row["heard"] >= 0,
                    "Invalid recorded speech update",
                )
            cost = row["instruction"] + 0.5 * (row.get("anticipation", 0) + row.get("heard", 0))
            ensure(
                abs(row["demonstration"] - cost) < 1e-5
                and all(0 <= row[k] <= 1 for k in ("motion_text", "image_text", "text_image")),
                "Instruction loss",
            )
        if future:
            for prefix in ("passive", "guided"):
                ensure(
                    row[prefix + "_error"] >= 0
                    and 0 <= row[prefix + "_state"] <= 1
                    and 0 <= row[prefix + "_rgb"] <= 1,
                    "Forecast diagnostic",
                )
        if active or caption or goal[0] is not None:
            ensure(0 <= row["final_norm"] <= 1.001, "Merged gradient exceeds cap")
    names = set().union(*(r.keys() for r in trace))
    keys = sorted(names - {"step", "source", "secondary", "practice", "distance", "lr"})
    return dict(
        steps=n,
        captions=sum("loss" in r for r in trace),
        practices=sum("goal_loss" in r for r in trace),
        demonstrations=sum("demonstration" in r for r in trace),
        conflicts={
            tag: sum(r.get(tag + "_cosine", 0) < 0 for r in trace)
            for tag in ("caption", "clip", "goal")
        },
        measurements={k: continual_lock.summary([r[k] for r in trace if k in r]) for k in keys},
    )


def verify(
    name,
    parent,
    pairing,
    *,
    seed=0,
    steps=3120,
    lr=0.0002,
    mode="plain",
    goals="none",
    paths="none",
    temporal=False,
    clips=64,
    implementation=CODE,
):
    path = integrate.ROOT / (name + ".json")
    log = audit.record(path)
    bundle = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=log["checkpoint"])
    spec = log["config"]
    config = replace(parent.model.config, paths=paths, temporal=temporal)
    ensure(
        bundle.info["integration"] == spec
        and bundle.info["count"] == log["count"]
        and bundle.info["config"] == asdict(config)
        and bundle.model.config == config,
        "Network definition changed",
    )
    scales = {**parent.calibration, "bridge": bridge.calibration(audit.record(bridge_data.INDEX))}
    ensure(bundle.calibration == scales, "Changed scale")
    for k, v in parent.info.items():
        if k not in ("sha256", "config", "count"):
            ensure(bundle.info[k] == v, "Mismatched parent " + k)
    expected = dict(
        parent=parent.info["sha256"],
        mode=mode,
        goals=goals,
        period=2,
        seed=seed,
        batch=128,
        captions=256,
        clips=clips,
        pairing=pairing,
        paths=paths,
        temporal=temporal,
        lr=lr,
        probe=64,
        steps=steps,
        precision="bf16",
        spoken=digest(spoken_data.INDEX),
        bridge=digest(bridge_data.INDEX),
        eligible={} if goals == "none" else practice_lock.ELIGIBLE,
        auxiliary=0 if mode == "plain" else 4096 * config.latent,
    )
    ensure(
        all(spec[k] == v for k, v in expected.items())
        and consolidation_lock.identify(spec["code"]) == implementation
        and spec.get("narration")
        == (digest(narration_train.INDEX) if pairing in bridge_mix.NARRATED else None),
        "Undeclared setting",
    )
    if mode == "plain":
        ensure(spec["targets"] is None, "Unexpected lexical target")
    else:
        ensure(
            spec["targets"]["digest"] == consolidation_lock.TARGETS[mode], "Incorrect vocabulary"
        )
    trace = schedule(spec, log["trace"], bundle.info["training"])
    return dict(
        model=log["checkpoint"], log=digest(path), parameters=log["count"], config=spec, trace=trace
    )


def pilots(write=False):
    audit.start()
    pack, ref = consolidation_lock.initial()
    records = {consolidation_lock.ORIGIN: ref, **{k: verify(k, pack, m) for k, m in PILOTS.items()}}
    base = records["ground_plain"]["config"]
    for k, mode in PILOTS.items():
        ensure(records[k]["config"] == dict(base, pairing=mode), "Unmatched pilot")
    return consolidation_lock.register(records, LOCK, write)


def followup(write=False):
    audit.start()
    pack, _ = consolidation_lock.initial()
    records = {k: verify(k, pack, m, implementation=SECOND) for k, m in FOLLOWUP.items()}
    base = records["ground_random_future"]["config"]
    for k, m in FOLLOWUP.items():
        expected = dict(base, pairing=m)
        if m in bridge_mix.NARRATED:
            expected["narration"] = digest(narration_train.INDEX)
        ensure(records[k]["config"] == expected, "Unmatched second round")
    return consolidation_lock.register(records, NEXT, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--followup", action="store_true")
    args = p.parse_args()
    for name, spec in (followup if args.followup else pilots)(args.write).items():
        print(name, spec["model"])
