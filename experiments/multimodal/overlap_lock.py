"""Check the registered loss, exact data schedule, parent and last update of each aspect experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from fiber.multimodal import load_checkpoint

from . import audit, freeze, overlap_fit, overlap_loss, spoken_data
from . import continual_lock as original
from .download import digest
from .robot_data import ensure

LOCK = freeze.ROOT / "aspects.json"
LOSS = "da0b3482d9f62b061d1d8f1d84be44808f7038c771daa9f9e4e45d87d032545c"
DRIVER = "3b381e05d49c67f842c32cfeda776368f8bb62270ba552e94cab4c4323b29958"
SCORE = "752fa29bf226d6020e0dbff116063a8fdd093527ef36f3be244066e62f7fa128"
SEEDS = (0, 42, 3072)
RULES = ("directed", "reciprocal")
PILOT = {f"screen_{rule}_s0": (rule, 0, 3328) for rule in overlap_loss.RULES}
FINAL = {f"aspect_{rule}_s{i}": (rule, i, original.STEPS) for rule in RULES for i in SEEDS}
CONTROL = tuple(f"shared12_s{i}" for i in SEEDS)


def expected(spec, reference, rule, seed, n):
    """The controls at seeds 42 and 3072 were trained on a different GPU."""
    ensure(spec["device"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition", "Unknown device")
    target = dict(
        reference, rule=rule, steps=n, loss_code=LOSS, trainer=DRIVER, device=spec["device"]
    )
    ensure(
        spec == target
        and spec["seed"] == seed
        and spec["mode"] == "projected"
        and spec["source"] == digest(spoken_data.INDEX)
        and hashlib.sha256(json.dumps(spec["code"], sort_keys=True).encode()).hexdigest()
        == original.CODE,
        "Mismatched parent, sampler or implementation",
    )


def verify(name, full):
    rule, seed, n = {**PILOT, **FINAL}[name]
    raw = audit.ROOT / "overlap_fit" / (name + ".json")
    record = audit.record(raw)
    spec = record["continuation"]
    expected(spec, full[f"shared12_s{seed}"]["config"], rule, seed, n)
    base = f"unified_s{seed}"
    parent = load_checkpoint(audit.MODELS / (base + ".pt"), sha256=freeze.lookup(base)["model"])
    child = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=record["checkpoint"])
    ensure(
        parent.info["sha256"] == spec["parent"] and parent.calibration == child.calibration,
        "Different initialization or calibration",
    )
    ensure(
        child.info == dict(parent.info, sha256=record["checkpoint"], continuation=spec)
        and child.info["count"] == record["count"] == 4436016,
        "Network mismatch",
    )
    stats = original.schedule(spec, record["trace"], parent.info["training"])
    return dict(model=record["checkpoint"], log=digest(raw), config=spec, trace=stats)


def run(*, pilot=False, write=False):
    audit.start()
    ensure(
        digest(Path(overlap_fit.__file__)) == DRIVER
        and digest(Path(overlap_loss.__file__)) == LOSS,
        "Changed training method",
    )
    ensure(not (pilot and write), "Cannot register partial study")
    ref = audit.record(freeze.ROOT / "continual.json")
    names = PILOT if pilot else {**PILOT, **FINAL}
    result = {n: verify(n, ref) for n in names}
    unique = {r["model"] for r in result.values()} | {ref[n]["model"] for n in CONTROL}
    ensure(len(unique) == len(names) + len(CONTROL), "Repeated weights")
    if write:
        with LOCK.open("x") as stream:
            stream.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    if not pilot:
        ensure(audit.record(LOCK) == result, "Evidence differs from registration")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--pilot", action="store_true")
    for name, row in run(**vars(p.parse_args())).items():
        print(name, row["model"])
