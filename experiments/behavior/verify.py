"""Recompute the published wrist errors from the released forecast and public data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .forecast import ARMS, observe
from .response import SPLIT, demonstrations, evaluate
from .train import validation, windows

RECORDS = Path("benchmarks/behavior")


def same(a, b):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Report fields changed")
        for k in a:
            same(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, atol=1.1e-5, rtol=1e-5)


def check(root, models):
    manifest = json.loads((RECORDS / "radio.json").read_text())
    files = manifest["files"]
    for path, entry in files.items():
        with (root / path).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Integrity failure on {path}")
    print("Verified", len(files), "public demonstration files")
    model = json.loads((models / "response.json").read_text())
    geometry = json.loads((RECORDS / "response.json").read_text())
    if geometry != model:
        raise ValueError("Model identity changed")
    report = json.loads((RECORDS / "errors.json").read_text())
    d = demonstrations(root)
    held = d["episode"] >= SPLIT
    s = d["state"][held]
    for arm, q, poses in (
        ("head", s[:, 53:56], d["head"][held]),
        ("left", observe(s, "left"), s[:, 17:24]),
        ("right", observe(s, "right"), s[:, 42:49]),
    ):
        stats = evaluate(q, poses, model[arm])
        same(stats, model[arm]["validation"])
        print("Verified measured-state geometry", arm, "on", stats["n"], "frames")
    with np.load(models / "forecast.npz", allow_pickle=False) as f:
        w = dict(f)
    for arm in ARMS:
        if any(not np.isfinite(x).all() for x in w.values()):
            raise ValueError("Non-finite weights")
        n = sum(x.size for k, x in w.items() if k.startswith(arm + "_") and not k.endswith("gain"))
        if n != report[arm]["parameters"]:
            raise ValueError("Parameter count changed")
        same(w[arm + "_gain"], report[arm]["gains"])
        for steps in (1, 16, 32):
            idx = windows(d, steps, False)
            if not np.all(held[idx]):
                raise ValueError("Training frame in a held-out window")
            metrics = validation(arm, idx, w, model[arm], d)
            same(metrics, report[arm][str(steps)])
            print(arm, steps, len(idx), "windows, mean error (mm)", metrics["fiber"]["mean_mm"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("demos"))
    p.add_argument("--models", type=Path, default=Path("models/behavior"))
    a = p.parse_args()
    check(a.root, a.models)
