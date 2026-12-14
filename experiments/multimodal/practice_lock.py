"""Register all four goal continuations before testing. No simulator data needed."""

import argparse
import hashlib
import json
import math

from fiber.multimodal import load_checkpoint

from . import audit, continual_lock, freeze, goal_learning, practice, protocol, train
from .download import digest
from .robot_data import ensure

CODE = "938361afd5f819144ebeaa68700fbb2104496869793208c32120605b772abe53"
ELIGIBLE = dict(pusht=33303, tworoom=21986, reacher=56947, cube=64128, libero=129812, cria=925351)
RUNS = {"practice_" + mode: mode for mode in goal_learning.MODES}
PRIMARY = "practice_slots"
LOCK = freeze.ROOT / "practice.json"


def schedule(spec, trace, sources):
    n = spec["steps"]
    old = train.order(practice.REPLAY_SEED + spec["seed"], n, list(sources))
    goals = goal_learning.schedule(spec["seed"], n, spec["mode"])
    ensure(len(trace) == n, "Incomplete training")
    active = spec["mode"] != "replay"
    cols = ["old_loss", "rehearsal_norm", "relative_update"]
    if active:
        cols.extend(
            [
                "goal_loss",
                "angle_loss",
                "control",
                "action_hit",
                "image_hit",
                "program_hit",
                "path_loss",
                "goal_norm",
                "preclip",
                "cosine",
            ]
        )
    for i, (r, prev, aux) in enumerate(zip(trace, old, goals, strict=True)):
        ensure(r["step"] == i + 1 and (r["source"], r["secondary"]) == prev, "Rehearsal order")
        ensure((r["practice"], r["distance"]) == aux, "Wrong goal")
        ensure(abs(r["lr"] - train.schedule(i, n, spec["lr"])) < 1e-12, "Learning rate")
        ensure(
            all(math.isfinite(v) for v in r.values() if isinstance(v, (float, int))),
            "Nonfinite trace",
        )
        measure = (i + 1) % spec["probe"] == 0 or i + 1 in (1, 16, n)
        ensure(("relative_update" in r) == measure, "Missing weight probe")
        ensure(
            set(r)
            == {"source", "step", "secondary", "distance", "practice", "lr"}
            | {k for k in cols if k != "relative_update" or measure},
            "Missing measurement",
        )
        ensure(r["rehearsal_norm"] >= 0, "Invalid gradient")
        if active:
            ensure(
                r["goal_norm"] >= 0 and 0 <= r["preclip"] <= 2.001 and abs(r["cosine"]) <= 1.001,
                "Gradient trace",
            )
            ensure(
                all(0 <= r[k] <= 1 for k in ("program_hit", "action_hit", "image_hit")),
                "Invalid retrieval rate",
            )
    return dict(
        steps=n,
        conflicts=sum(r["cosine"] < 0 for r in trace) if active else None,
        clipped=sum(r["preclip" if active else "rehearsal_norm"] > 1 for r in trace),
        **{k: continual_lock.summary([r[k] for r in trace if k in r]) for k in cols},
    )


def verify(name, mode, parent):
    file = audit.ROOT / "practice" / (name + ".json")
    log = audit.record(file)
    child = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=log["checkpoint"])
    spec = log["practice"]
    ensure(child.info["practice"] == spec, "Trace differs from checkpoint")
    ensure(child.info["count"] == log["count"] == 4436016, "Weight count")
    ensure(child.calibration == parent.calibration, "Altered normalization")
    info = {k: v for k, v in child.info.items() if k not in ("practice", "sha256")}
    ensure(info == {k: v for k, v in parent.info.items() if k != "sha256"}, "Altered parent")
    expected = dict(
        mode=mode,
        seed=0,
        batch=128,
        lr=0.0002,
        steps=11700,
        probe=64,
        precision="bf16",
        eligible=ELIGIBLE,
        parent=parent.info["sha256"],
    )
    ensure(all(spec[k] == v for k, v in expected.items()), "Changed training settings")
    ensure(
        hashlib.sha256(json.dumps(spec["code"], sort_keys=True).encode()).hexdigest() == CODE,
        "Unregistered source code",
    )
    stats = schedule(spec, log["trace"], parent.info["training"])
    return dict(model=log["checkpoint"], log=digest(file), config=spec, trace=stats)


def run(write=False):
    audit.start()
    base = protocol.PRIMARY
    parent = load_checkpoint(audit.MODELS / (base + ".pt"), sha256=freeze.lookup(base)["model"])
    out = {k: verify(k, m, parent) for k, m in RUNS.items()}
    for k, m in RUNS.items():
        ensure(out[k]["config"] == {**out[PRIMARY]["config"], "mode": m}, "Unmatched study")
    if write:
        LOCK.parent.mkdir(exist_ok=True, parents=True)
        with LOCK.open("x") as f:
            f.write(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ensure(audit.record(LOCK) == out, "Different weights or training traces")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    for name, entry in run(p.parse_args().write).items():
        print(name, entry["model"])
