"""Check all decoded browser frames against simulator poses and contacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .transcript import check, sha
from .turn_export import SCALE
from .turn_report import shape
from .turn_view import DEST, trajectory


def compare(file, source=DEST, external=False):
    digest = json.loads(file.read_text())
    frames = 0
    for ref in range(int(external) + 1):
        methods, seeds, _, _, _ = shape(bool(ref))
        for k in methods:
            for s in seeds:
                with np.load(source / trajectory(k, s), allow_pickle=False) as f:
                    display = np.column_stack([np.rint(f["states"] * SCALE), f["contact"]])
                    reference = sha(display.astype("<i4").tobytes())
                    check(digest.pop(f"{k}/{s}") == reference, f"Display mismatch on {k}/{s}")
                    frames += len(display)
    check(not digest, "Additional files")
    print("Decoded and matched", frames, "frames")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path, nargs="?", default=Path("artifacts/browser/frames.json"))
    p.add_argument("--source", type=Path, default=DEST)
    p.add_argument("--external", action="store_true")
    compare(**vars(p.parse_args()))
