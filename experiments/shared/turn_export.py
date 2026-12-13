"""Bundle command-level replays and independent grades as a self-contained viewer."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .transcript import check, sha
from .turn_report import shape
from .turn_return import read_cases
from .turn_view import DEST, table, trajectory, verify

UI = Path("viewer")
OUTPUT = Path("output/visualizations/Fiber-JEPA-unified.html")
# Exact integer frames and contact bits, plus quantized display coordinates.
SCALE = np.array([16, 16, 16, 16, 4096])
LABELS = {
    "shared": ("Shared", 5),
    "geometric": ("Geometric paths", 5),
    "short": ("Short retries", 5),
    "unified": ("Unified", 5),
    "wide": ("Unified + boundary", 5),
    "rolling": ("Rolling", 10),
    "late": ("Late", 10),
    "retained": ("Late + previous image", 10),
    "both": ("Late + boundary", 10),
    "rolling_final": ("Rolling + last look", 10),
    "late_final": ("Late + last look", 10),
    "both_final": ("Late + boundary + last look", 10),
    "e5": ("INTACT E5", 5),
    "e5_ten": ("INTACT E5", 10),
    "e5_direct": ("INTACT E5", 25),
    "hjepa_l2": ("H-JEPA L2", 10),
    "lewm": ("LeWorldModel", 10),
}


def pack(states, contacts):
    """Use unsigned varints of zigzag deltas. Reserve angle bit zero for contact."""
    check(np.isfinite(states).all() and np.max(np.abs(states * SCALE)) < 2**27, "Display range")
    coord = np.rint(states * SCALE).astype(np.int32)
    coord[:, 4] = 2 * coord[:, 4] + contacts.astype(np.int32)
    delta = np.diff(coord, axis=0, prepend=np.zeros((1, 5), dtype=np.int32)).ravel()
    values = (delta << 1) ^ (delta >> 31)
    columns = []
    for n in range(5):
        # Represent omitted bytes by a sentinel outside the uint8 range.
        b = (values & 127) | ((values >= 128).astype(np.int32) << 7)
        columns.append(np.where((n > 0) & (values == 0), 256, b).astype(np.uint16))
        values = values >> 7
    check(not values.any(), "Display overflow")
    blocks = np.column_stack(columns).ravel()
    return base64.b64encode(blocks[blocks < 256].astype(np.uint8).tobytes()).decode("ascii")


def payload(src, external):
    cases, _ = read_cases("independent")
    doc = {
        "scale": SCALE.tolist(),
        "tasks": [[r["kind"], r["goal"][:5]] for r in cases],
        "methods": {},
        "count": 0,
    }
    for peer in range(1 + int(external)):
        keys, seeds, ids, _, _ = shape(bool(peer))
        grades = table(bool(peer))
        for k in keys:
            fits = []
            for s in seeds:
                with np.load(src / trajectory(k, s), allow_pickle=False) as f:
                    xy = dict(f)
                verify(xy, k, s, cases, grades)
                hits = [int(grades[k, s, i]["first"]) for i in ids]
                fits.append(
                    {
                        "seed": s,
                        "hits": hits,
                        "movie": pack(xy["states"], xy["contact"]),
                    }
                )
                doc["count"] += len(hits)
            label, step = LABELS[k]
            doc["methods"][k] = {
                "name": label,
                "step": step,
                "last": bool(peer or k.endswith("_final")),
                "external": bool(peer),
                "ids": [int(i) for i in ids],
                "fits": fits,
            }
            print(k, len(ids) * len(fits), flush=True)
    return doc


def build(src=DEST, dest=OUTPUT, external=False):
    template = (UI / "index.html").read_text()
    body = payload(src, external)
    for token, part in [
        ("@@CSS@@", (UI / "board.css").read_text()),
        ("@@JS@@", (UI / "replay.js").read_text()),
        ("@@DATA@@", json.dumps(body, separators=(",", ":"), allow_nan=False)),
    ]:
        check(template.count(token) == 1, "Template")
        template = template.replace(token, part)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(template)
    print(body["count"], dest.stat().st_size, sha(dest.read_bytes()), dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, default=DEST)
    p.add_argument("--dest", type=Path, default=OUTPUT)
    p.add_argument("--external", action="store_true")
    build(**vars(p.parse_args()))
