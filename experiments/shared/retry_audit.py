"""Test whether the wider retry changed the first 50 commands on development."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .exploration import DEST, trial
from .transcript import FITS, ROOT, check, emit, inventory, read, sha


def audit(root):
    ledger = {**inventory("shared-retry"), **inventory("shared-proposals")}
    counts = {}
    digest = bytearray()
    for seed in FITS:

        def records(folder, variant):
            name = Path(folder) / "distance" / str(seed) / (variant + ".json")
            file = root / name
            check(sha(file.read_bytes()) == ledger[str(ROOT / name)]["sha256"], "File changed")
            raw = read(file)
            check(len(raw["records"]) == 128 and raw["config"]["budget"] == 90, "Panel size")
            return raw["records"]

        old = records("portable", "prior_focus")
        check(old == records("renew", "same"), "Unchanged implementation")
        new = records("renew", "widen")
        changed = 0
        gains = losses = 0
        for x, y in zip(new, old, strict=True):
            a, b = trial(x, 2, 90), trial(y, 2, 90)
            check(all(x[k] == y[k] for k in ("row", "episode", "start")), "Different pair")
            check(x["actions"][:50] == y["actions"][:50], "Early action changed")
            digest.extend(np.asarray(x["actions"][:50], dtype="<f4").tobytes())
            changed += x["actions_sha256"] != y["actions_sha256"]
            gains += int(a > 0 and not b)
            losses += int(b > 0 and not a)
        counts[str(seed)] = dict(
            unchanged_through_50=len(old), changed=changed, won=gains, lost=losses
        )
    return dict(per_fit=counts, prefix_sha256=sha(bytes(digest)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    audit_table = audit(args.raw)
    emit(DEST / "prefix.json", audit_table, args.write)
    print(audit_table)
