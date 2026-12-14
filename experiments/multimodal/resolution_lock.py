"""Audit the code, source schedules, gradient trace and weights for a shared resolution."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from fiber.multimodal import load_checkpoint
from fiberjepa import resolution

from . import (
    audit,
    focus_fit,
    focus_loss,
    freeze,
    overlap_eval,
    resolution_eval,
    resolution_fit,
    resolution_loss,
    spoken_data,
    spoken_eval,
)
from . import continual_lock as original
from .download import digest
from .robot_data import ensure

PROTOCOL = freeze.ROOT.parent / "resolution_plan.json"
LOCK = freeze.ROOT / "resolution.json"
SEEDS = (0, 42, 3072)
FOCUS = {f"try_{k}_s0": (k, 0, 3328) for k in focus_loss.RULES}
SHORT = {f"try_{k}_s0": (k, 0, 3328) for k in resolution_loss.RULES}
FINAL = {f"scene_projection_s{i}": ("projection", i, original.STEPS) for i in SEEDS}
ALL = {**FOCUS, **SHORT, **FINAL}


def protocol():
    files = (
        resolution,
        resolution_fit,
        resolution_loss,
        resolution_eval,
        focus_fit,
        focus_loss,
        overlap_eval,
        spoken_eval,
    )
    return dict(
        training={k: list(v) for k, v in ALL.items()},
        program=digest(Path(__file__)),
        code={m.__name__: digest(Path(m.__file__)) for m in files},
        controls=digest(freeze.ROOT / "continual.json"),
        aspects=digest(freeze.ROOT / "aspects.json"),
        primary=["predict_audio_to_text", "predict_audio_to_rgb"],
        compare="shared12",
        rank=64,
        readout="learned",
    )


def validate_protocol():
    ensure(protocol() == audit.record(PROTOCOL), "Changed experiment")


def verify(name, reference):
    rule, seed, n = ALL[name]
    scene = name not in FOCUS
    folder, fit, loss = (
        ("resolution_fit", resolution_fit, resolution_loss)
        if scene
        else ("focus_fit", focus_fit, focus_loss)
    )
    path = audit.ROOT / folder / (name + ".json")
    data = audit.record(path)
    spec = data["continuation"]
    base = reference[f"shared12_s{seed}"]["config"]
    expected = dict(
        base,
        steps=n,
        rule=rule,
        loss_code=digest(Path(loss.__file__)),
        trainer=digest(Path(fit.__file__)),
        device=spec["device"],
    )
    if scene:
        expected["metric"] = digest(Path(resolution.__file__))
    ensure(
        spec == expected
        and spec["seed"] == seed
        and spec["source"] == digest(spoken_data.INDEX)
        and spec["mode"] == "projected"
        and hashlib.sha256(json.dumps(spec["code"], sort_keys=True).encode()).hexdigest()
        == original.CODE,
        "Different training plan",
    )
    parent_name = f"unified_s{seed}"
    parent = load_checkpoint(
        audit.MODELS / (parent_name + ".pt"), sha256=freeze.lookup(parent_name)["model"]
    )
    loader = resolution.load if scene else load_checkpoint
    child = loader(audit.MODELS / (name + ".pt"), sha256=data["checkpoint"])
    ensure(
        parent.info["sha256"] == spec["parent"] and child.calibration == parent.calibration,
        "Changed calibration or start",
    )
    expected_info = dict(parent.info, sha256=data["checkpoint"], continuation=spec)
    if scene:
        expected_info.update(scene_format="fiber-resolution-v1", count=4444208, base_count=4436016)
        ensure(tuple(child.model.coarse.weight.shape) == (64, 128), "Different projection")
    ensure(child.info == expected_info and child.info["count"] == data["count"], "Wrong predictor")
    trace = original.schedule(spec, data["trace"], parent.info["training"])
    more = scene and resolution_loss.RULES[rule][0]
    for r in data["trace"]:
        ensure(
            ("extra" in r) == more and (not more or 1 < r["extra"] <= spec["captions"]),
            "Wrong extra observations",
        )
    return dict(model=data["checkpoint"], log=digest(path), config=spec, trace=trace)


def run(names, *, write=False):
    audit.start()
    validate_protocol()
    ref = audit.record(freeze.ROOT / "continual.json")
    results = {k: verify(k, ref) for k in names}
    ensure(len({r["model"] for r in results.values()}) == len(names), "Repeated model")
    if write:
        ensure(set(names) == set(ALL), "Cannot freeze partial evidence")
        with LOCK.open("x") as f:
            json.dump(results, f, allow_nan=False, indent=2)
            f.write("\n")
    if set(names) == set(ALL):
        ensure(audit.record(LOCK) == results, "Changed runs")
    return results


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--plan", action="store_true")
    q.add_argument("--write", action="store_true")
    q.add_argument("--names", nargs="+", choices=tuple(ALL), default=tuple(ALL))
    a = q.parse_args()
    if a.plan:
        ensure(
            not any((audit.MODELS / (n + ".pt")).exists() for n in FINAL),
            "Full fits already present",
        )
        with PROTOCOL.open("x") as f:
            json.dump(protocol(), f, indent=2)
            f.write("\n")
        validate_protocol()
    else:
        for key, r in run(a.names, write=a.write).items():
            print(key, r["model"])
