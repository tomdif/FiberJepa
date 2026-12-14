"""Bind each thirteen-source fit to its parents, controls, corrections and optimizer steps."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from fiber.multimodal import load_checkpoint

from . import (
    adaptive_lock,
    audit,
    consolidation_lock,
    continual_lock,
    freeze,
    integration_lock,
    refinement_lock,
)
from .robot_data import ensure

STEPS = 15600
RATE = 0.00015
CORRECTION = "26e25c47d3dac05b4f8add480b6486571e916207ebb77661b24f946aeef7f95e"
LOCK = freeze.ROOT / "integration.json"
PRIMARY = "fiber13_s0"


@dataclass(frozen=True)
class Setting:
    seed: int = 0
    pairing: str = "spoken_future"
    goals: str = "slots"
    history: bool = True

    @property
    def parent(self):
        return f"shared12_s{self.seed}"


RUNS = {
    PRIMARY: Setting(),
    "fiber13_s42": Setting(seed=42),
    "fiber13_s3072": Setting(seed=3072),
    "fiber13_base": Setting(history=False),
    "fiber13_replay": Setting(pairing="none"),
    "fiber13_nogoal": Setting(goals="none"),
    "fiber13_written": Setting(pairing="random_future"),
}


def names(name):
    ensure(name in RUNS, "Unknown joint run")
    suffix = name.removeprefix("fiber13_")
    return (
        "integrated_" + suffix,
        "correction13_" + suffix + "_local",
        "correction13_" + suffix + "_latent",
        name,
    )


def load(name, record):
    return load_checkpoint(audit.MODELS / (name + ".pt"), sha256=record["model"])


def verify(name, stage="all", *, preliminary=False):
    a = RUNS[name]
    backbone, local, latent, final = names(name)
    if preliminary:
        parent = continual_lock.verify(a.parent, a.seed, "projected")
    else:
        parent = audit.record(freeze.ROOT / "continual.json")[a.parent]
    entry = integration_lock.verify(
        backbone,
        load(a.parent, parent),
        a.pairing,
        seed=a.seed,
        steps=STEPS,
        lr=RATE,
        mode="plain",
        goals=a.goals,
        paths="area" if a.history else "none",
        temporal=a.history,
        implementation=integration_lock.SECOND,
    )
    expected = 4772904 if a.history else 4436016
    ensure(entry["parameters"] == expected, "Wrong joint width")
    t = entry["trace"]
    ensure(
        t["practices"] == STEPS // 2 * int(a.goals == "slots")
        and t["captions"] == STEPS // 2
        and t["demonstrations"] == STEPS * int(a.pairing != "none"),
        "Exposure mismatch",
    )
    result = {backbone: entry}
    if stage == "joint":
        return result
    base = load(backbone, entry)
    for key, mode in ((local, "local"), (latent, "latent")):
        item = refinement_lock.verify(11, mode, base, name=key)
        ensure(
            consolidation_lock.identify(item["config"]["code"]) == CORRECTION, "Correction version"
        )
        child = load(key, item)
        for k, v in base.info.items():
            if k not in ("count", "config", "sha256"):
                ensure(child.info[k] == v, "Correction ancestry")
        result[key] = dict(**item, parameters=child.info["count"])
    left = result[local]["config"]
    ensure(result[latent]["config"] == dict(left, mode="latent"), "Different correction inputs")
    if stage == "correction":
        return result
    ensure(stage == "all", "Unknown stage")
    result[final] = adaptive_lock.verify(
        final, load(latent, result[latent]), *adaptive_lock.scalar()
    )
    ensure(result[final]["parameters"] == expected + 225810, "Unexpected final size")
    return result


def run(write=False):
    audit.start()
    records = {}
    for name in RUNS:
        records.update(verify(name))
        print(name, records[name]["parameters"], records[name]["model"], flush=True)
    return consolidation_lock.register(records, LOCK, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--inspect", choices=RUNS)
    p.add_argument("--stage", choices=("joint", "correction", "all"), default="all")
    args = p.parse_args()
    if args.inspect:
        ensure(not args.write, "Inspecting a fit does not register results")
        audit.start()
        for key, row in verify(args.inspect, args.stage, preliminary=True).items():
            print(key, row["model"])
    else:
        ensure(args.stage == "all", "Only complete models can be registered")
        run(args.write)
