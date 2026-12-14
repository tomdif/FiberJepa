"""Rotate or translate coordinates of the very same wrist and object measurements."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from . import analysis, reference
from . import coupling_fit as data
from . import object_memory as om
from . import protocol as p


def axes(w, angle, translation):
    c, s = math.cos(angle), math.sin(angle)
    r = w.new_tensor([[c, s], [-s, c]])
    a = w.clone()
    a[..., :2] = w[..., :2] @ r + w.new_tensor(translation)
    if w.shape[-1] == 4:
        a[..., 3] += angle
    elif w.shape[-1] == 7:
        a[..., 3:5] = w[..., 3:5] @ r
    else:
        raise ValueError("Expected an object pose or wrist path")
    return a


@torch.inference_mode()
def check(model, record):
    x, path, n, y = record
    original = model(x, path, n)
    error = 1000 * torch.linalg.vector_norm(original.pose[:, :3] - y[:, :3], dim=1)
    rows = []
    for case, offset in (("turn", (0, 0)), ("translation", (0.71, -0.23)), ("both", (-0.41, 0.18))):
        for j in [0] if case == "translation" else range(1, 24):
            a = j * math.pi / 12
            update = model(axes(x, a, offset), axes(path, a, offset), n)
            pose = axes(original.pose, a, offset)
            target = axes(y, a, offset)
            current = 1000 * (update.pose[:, :3] - target[:, :3]).norm(dim=1)
            rows.append(
                dict(
                    case=case,
                    degrees=15 * j,
                    dx=offset[0],
                    dy=offset[1],
                    n=len(n),
                    max_fraction=float((original.fraction - update.fraction).abs().max()),
                    max_position_mm=1000
                    * float((pose[:, :3] - update.pose[:, :3]).norm(dim=1).max()),
                    max_turn_rad=float((pose[:, 3] - update.pose[:, 3]).abs().max()),
                    max_delta_mm=float((current - error).abs().max()),
                )
            )
    return rows


def run(write=False):
    torch.set_num_threads(1)
    dev, held = data.dataset("development")
    rows = check(om.predictor("full", 0), dev)
    card = json.loads(om.file("full", 0)[1].read_text())
    bounds = {k: max(r[k] for r in rows) for k in rows[0] if k.startswith("max_")}
    p.check(bounds["max_position_mm"] < 0.01 and bounds["max_turn_rad"] < 0.001, "Changed motion")
    record = dict(
        source=held,
        weights=card["digest"],
        calls=sum(x["n"] for x in rows),
        maximum=bounds,
        transforms=rows,
    )
    path = reference.DIR / "reference_frame.json"
    if write:
        analysis.save(path, record, True)
    older = json.loads(path.read_text())
    for k in ("source", "weights", "calls"):
        p.check(older[k] == record[k], "Different recording or model")
    for x, y in zip(older["transforms"], rows, strict=True):
        for key, value in y.items():
            if key.startswith("max_"):
                np.testing.assert_allclose(
                    value, x[key], rtol=0, atol=0.001 if key.endswith("mm") else 1e-4
                )
            else:
                p.check(value == x[key], "Changed frame")
    print(record["calls"], bounds)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    run(q.parse_args().write)
