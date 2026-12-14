"""Check the second-stage training schedule and link every size to its frozen parent."""

import argparse
import json

from fiber.multimodal import load_checkpoint

from . import audit, continual_lock, freeze
from .robot_data import ensure

RUNS = {
    "voice_micro42": ("unified_micro42", 1035048),
    "voice_base42": ("unified_base42", 17086608),
    "voice_large42": ("unified_large42", 56327584),
}
REFERENCE = "shared12_s42"
LOCK = freeze.ROOT / "caption_scale.json"


def run(write=False):
    audit.start()
    runs = {}
    reference = continual_lock.verify(REFERENCE, 42, "projected")
    for name, (previous, n) in RUNS.items():
        parent = load_checkpoint(
            audit.MODELS / (previous + ".pt"), sha256=freeze.lookup(previous)["model"]
        )
        item = continual_lock.verify_child(
            name, parent, 42, "projected", continual_lock.CODE, count=n
        )
        spec = item["config"]
        other = reference["config"]
        changed = {k for k in spec.keys() | other.keys() if spec.get(k) != other.get(k)}
        ensure(
            "parent" in changed and changed <= {"parent", "device", "torch"},
            "Unmatched configuration",
        )
        runs[name] = item
    if write:
        with LOCK.open("x") as f:
            json.dump(runs, f, indent=2, allow_nan=False)
            f.write("\n")
    ensure(audit.record(LOCK) == runs, "Different training evidence")
    return runs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    for k, r in run(p.parse_args().write).items():
        print(k, r["model"])
