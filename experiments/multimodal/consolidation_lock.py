"""Verify the auxiliary loss, exact paired schedules, source digests and inference network."""

from __future__ import annotations

import argparse
import hashlib
import json
import math

from fiber.multimodal import load_checkpoint

from . import (
    audit,
    consensus,
    consolidate,
    continual_lock,
    freeze,
    practice_lock,
    protocol,
    spoken,
    spoken_data,
    train,
)
from .download import digest
from .robot_data import ensure

ORIGIN = "partial4096"
PARTIAL = "783aa4a56b2a7b927675989c582bb090f38aef741f11708408e32638e9fb031f"
PILOTS = {"concept_" + tag: tag for tag in consensus.MODES}
IMPLEMENTATION = "99f6f93ee4eb9ea756a3653d9683057a738513877fa4b69aae914632cdc61124"
TARGETS = {
    "one": "28be75f53b00cdd3d5535c17f3d516a1e168c84a67b7785ff140476555a4b8a1",
    "group": "cf3c758725c70559423f26a2870fd79221712aa60b7be26cba58e327858d3bf4",
}
PILOT_PATH = freeze.ROOT / "concepts.json"


def identify(code):
    return hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()


def initial():
    path = audit.ROOT / (ORIGIN + ".json")
    log = audit.record(path)
    packet = load_checkpoint(audit.MODELS / (ORIGIN + ".pt"), sha256=PARTIAL)
    entry = packet.info["pilot_origin"]
    spec = entry["source"]
    ensure(
        spec["parent"] == freeze.lookup(protocol.PRIMARY)["model"]
        and spec["mode"] == "projected"
        and spec["seed"] == 0
        and entry == log["origin"]
        and packet.info["count"] == 4436016
        and log["checkpoint"] == PARTIAL
        and entry["steps"] == len(log["trace"]) == 4096
        and identify(spec["code"]) == continual_lock.CODE,
        "Different intermediate model",
    )
    old = train.order(30017, 4096, list(packet.info["training"]))
    for i, (r, s) in enumerate(zip(log["trace"], old, strict=True)):
        ensure(
            r["step"] == i + 1
            and (r["source"], r["secondary"]) == s
            and abs(r["lr"] - train.schedule(i, 26624, spec["lr"])) < 1e-18
            and all(math.isfinite(v) for v in r.values() if isinstance(v, (int, float))),
            "Invalid partial log",
        )
    return packet, dict(model=PARTIAL, log=digest(path), steps=4096, config=spec)


def schedule(spec, trace, sources):
    n = spec["steps"]
    old = train.order(spec["seed"] + 107113, n, list(sources))
    aux = consolidate.goal_at(spec)
    ensure(len(trace) == n, "Missing updates")
    words = spec["mode"] != "plain"
    cols = [
        "old_loss",
        "caption_norm",
        "caption_input",
        "caption_preclip",
        "caption_cosine",
        "loss",
        "relative_update",
    ]
    if words:
        cols.extend(["word_hit", "word_loss", "base_loss", "readout_norm"])
    if spec["goals"] != "none":
        cols.extend(
            ["goal_loss", "goal_norm", "control", "program_hit", "goal_cosine", "goal_preclip"]
        )
    directions = {a + "_to_" + b for a in spoken.MODALITIES for b in spoken.MODALITIES if a != b}
    for i, (r, s, g) in enumerate(zip(trace, old, aux, strict=True)):
        ensure(
            r["step"] == i + 1
            and (r["source"], r["secondary"]) == s
            and (r["practice"], r["distance"]) == g,
            "Training order",
        )
        ensure(abs(r["lr"] - train.schedule(i, n, spec["lr"])) < 1e-12, "Learning rate")
        ensure(
            all(math.isfinite(v) for v in r.values() if isinstance(v, (int, float))),
            "Nonfinite statistic",
        )
        measure = (i + 1) % spec["probe"] == 0 or i + 1 in (1, 16, n)
        ensure(("relative_update" in r) == measure, "Missing update probe")
        expect = directions | {"joint_to_" + spoken.MODALITIES[i % 3]}
        ensure(
            {k for k in r if "_to_" in k} == expect and all(0 <= r[k] <= 1 for k in expect),
            "Missing caption direction",
        )
        ensure(
            ("word_loss" in r) == words and ("goal_loss" in r) == (g[0] is not None),
            "Wrong supervision",
        )
        if words:
            ensure(
                abs(r["base_loss"] + consensus.WEIGHT * r["word_loss"] - r["loss"]) < 1e-5
                and r["word_loss"] >= 0
                and 0 <= r["word_hit"] <= 1.00001
                and r["readout_norm"] >= 0,
                "Word objective",
            )
        if g[0] is not None:
            ensure(
                0 <= r["program_hit"] <= 1
                and 0 <= r["goal_preclip"] <= 2.001
                and 0 <= r["caption_input"] <= 1.001
                and r["goal_norm"] >= 0
                and abs(r["goal_cosine"]) <= 1.001,
                "Goal gradient trace",
            )
        ensure(
            0 <= r["caption_preclip"] <= 2.001
            and abs(r["caption_cosine"]) <= 1.001
            and r["caption_norm"] >= 0
            and r["caption_input"] >= 0,
            "Caption gradient trace",
        )
    return dict(
        steps=n,
        conflicts=sum(r["caption_cosine"] < 0 for r in trace),
        clipped=sum(r["caption_preclip"] > 1 for r in trace),
        **{k: continual_lock.summary([r[k] for r in trace if k in r]) for k in cols},
    )


def verify(
    name,
    parent,
    mode,
    *,
    steps=3120,
    seed=0,
    goals="none",
    period=2,
    lr=0.0002,
    code=IMPLEMENTATION,
):
    path = consolidate.ROOT / (name + ".json")
    log = audit.record(path)
    child = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=log["checkpoint"])
    spec = log["config"]
    ensure(
        child.info["consolidation"] == spec
        and child.info["count"] == log["count"]
        and child.calibration == parent.calibration,
        "Changed model",
    )
    old = {k: v for k, v in parent.info.items() if k != "sha256"}
    current = {k: v for k, v in child.info.items() if k not in ("sha256", "consolidation")}
    ensure(old == current, "New parameters or different parent")
    expected = dict(
        parent=parent.info["sha256"],
        mode=mode,
        seed=seed,
        goals=goals,
        period=period,
        batch=128,
        captions=256,
        steps=steps,
        lr=lr,
        probe=64,
        precision="bf16",
        source=digest(spoken_data.INDEX),
        eligible={} if goals == "none" else practice_lock.ELIGIBLE,
        auxiliary=0 if mode == "plain" else 4096 * child.model.config.latent,
    )
    ensure(
        all(spec[k] == v for k, v in expected.items()) and identify(spec["code"]) == code,
        "Undeclared recipe",
    )
    if mode == "plain":
        ensure(spec["targets"] is None, "Unexpected supervision")
    else:
        ensure(spec["targets"]["digest"] == TARGETS[mode], "Unexpected word targets")
    trace = schedule(spec, log["trace"], child.info["training"])
    return dict(model=log["checkpoint"], log=digest(path), config=spec, trace=trace)


def register(records, path, write):
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            f.write(json.dumps(records, indent=2, allow_nan=False) + "\n")
    ensure(audit.record(path) == records, "Changed record")
    return records


def pilots(write=False):
    audit.start()
    pack, ref = initial()
    records = {ORIGIN: ref, **{k: verify(k, pack, m) for k, m in PILOTS.items()}}
    base = records["concept_plain"]["config"]
    for name in PILOTS:
        other = records[name]["config"]
        ensure(
            all(
                other[k] == v for k, v in base.items() if k not in ("mode", "targets", "auxiliary")
            ),
            "Unmatched concept trial",
        )
    return register(records, PILOT_PATH, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    for k, r in pilots(p.parse_args().write).items():
        print(k, r["model"])
