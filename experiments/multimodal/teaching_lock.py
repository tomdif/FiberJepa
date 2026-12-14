"""Verify nine leave-one-sensor-out fits against the three registered full runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from fiber.multimodal import load_checkpoint

from . import audit, continual_lock, freeze, spoken, train, withhold
from .download import digest
from .robot_data import ensure

LOCK = freeze.ROOT / "teaching.json"
TRAINER = "3f36e3be2392d56c38e3b3151a517ef705db347eaf41e4db86a95c6924328221"
SEEDS = (0, 42, 3072)
RUNS = {f"omit_{kind}_s{i}": (kind, i) for kind in spoken.MODALITIES for i in SEEDS}


def schedule(trace, spec, sources):
    n = spec["steps"]
    ensure(len(trace) == n > 0, "Incomplete training")
    retained = [k for k in spoken.MODALITIES if k != spec["withheld"]]
    ensure(len(retained) == 2, "Unknown sensor")
    needed = {f"{a}_to_{b}" for a in retained for b in retained if a != b}
    plan = train.order(spec["seed"] + 30017, n, list(sources))
    for i, (sample, expected) in enumerate(zip(trace, plan, strict=True)):
        ensure(
            sample["step"] == i + 1 and (sample["source"], sample["secondary"]) == expected,
            "Rehearsal order",
        )
        ensure(abs(sample["lr"] - train.schedule(i, n, spec["lr"])) < 1e-12, "Learning rate")
        ensure(
            all(math.isfinite(v) for v in sample.values() if type(v) in (int, float)),
            "Nonfinite trace",
        )
        metrics = {k for k in sample if "_to_" in k and not k.startswith("old_")}
        ensure(metrics == needed and all(0 <= sample[k] <= 1 for k in metrics), "Unexpected pair")
        probe = (i + 1) % spec["probe"] == 0 or i + 1 in (1, 16, n)
        ensure(
            probe == ("relative_update" in sample) and sample.get("relative_update", 0) >= 0,
            "Update probe",
        )
        ensure(
            sample["rehearsal_norm"] >= 0
            and sample["caption_norm"] >= 0
            and 0 <= sample["preclip"] <= 2.001
            and abs(sample["cosine"]) <= 1.001,
            "Gradient probes",
        )
    cols = [
        "loss",
        "old_loss",
        "preclip",
        "cosine",
        "relative_update",
        "caption_norm",
        "rehearsal_norm",
    ]
    return dict(
        steps=n,
        conflicts=sum(r["cosine"] < 0 for r in trace),
        clipped=sum(r["preclip"] > 1 for r in trace),
        **{
            k: continual_lock.summary([r[k] for r in trace if k in r])
            for k in [*cols, *sorted(needed)]
        },
    )


def verify(name, full):
    kind, i = RUNS[name]
    origin = f"unified_s{i}"
    trainer = digest(Path(withhold.__file__))
    ensure(TRAINER == trainer, "Changed paired training")
    raw = audit.ROOT / "withhold" / (name + ".json")
    packet = audit.record(raw)
    spec = packet["continuation"]
    ref = full[f"shared12_s{i}"]["config"]
    ensure(
        spec == dict(ref, withheld=kind, trainer=TRAINER),
        "Control differs in more than the selected channel or driver",
    )
    sha = hashlib.sha256(json.dumps(spec["code"], sort_keys=True).encode()).hexdigest()
    ensure(
        sha == continual_lock.CODE
        and ref["mode"] == "projected"
        and ref["steps"] == continual_lock.STEPS,
        "Different code or exposure",
    )
    parent = load_checkpoint(audit.MODELS / (origin + ".pt"), sha256=freeze.lookup(origin)["model"])
    child = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=packet["checkpoint"])
    ensure(
        parent.info["sha256"] == spec["parent"] and parent.calibration == child.calibration,
        "Different calibration or parent",
    )
    expected = dict(parent.info, sha256=packet["checkpoint"], continuation=spec)
    ensure(
        child.info == expected and packet["count"] == child.info["count"] == 4436016,
        "Network changed",
    )
    trace = schedule(packet["trace"], spec, parent.info["training"])
    return dict(model=packet["checkpoint"], log=digest(raw), config=spec, trace=trace)


def run(write=False):
    audit.start()
    full = audit.record(freeze.ROOT / "continual.json")
    result = {name: verify(name, full) for name in RUNS}
    ensure(len({r["model"] for r in result.values()}) == 9, "Repeated checkpoint")
    if write:
        with LOCK.open("x") as stream:
            stream.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    ensure(audit.record(LOCK) == result, "Evidence differs from registration")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    for name, r in run(p.parse_args().write).items():
        print(name, r["model"])
