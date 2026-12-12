"""Pack a standalone replay viewer with all the trajectories and exact hold times."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .analyze import CELLS, check, decode
from .design import ANGLE, BODIES, CAMERAS, METHODS, POSITION, SEEDS, STEPS, N, planar
from .records import BASE, RAW, key, load_cases, pose_errors, read


def encode(frames):
    """Quantize for display only. Grading uses full-precision states in the archive."""
    values = np.asarray(frames, dtype=np.float64).copy()
    values[..., :4] = (values[..., :4] + 32) * 100
    values[..., 4] = np.mod(values[..., 4], 2 * np.pi) * 10000
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 65535:
        raise ValueError("Position outside the display encoding")
    return np.rint(values).astype("<u2")


def flags(distance, angle):
    """One bit per post-command grade, calculated before rounding for display."""
    if distance.shape != angle.shape or distance.shape[-1] != STEPS:
        raise ValueError("Expected 25 distance and angle errors")
    inside = (distance <= POSITION) & (angle <= ANGLE)
    return (inside.astype(np.uint32) << np.arange(STEPS, dtype=np.uint32)).sum(-1, dtype=np.uint32)


def pack(root, cases):
    data = np.empty((len(CELLS), len(SEEDS), N, len(METHODS), STEPS, 5), dtype="<u2")
    states = np.empty(data.shape[:-2], dtype=np.uint32)
    for i, (shape, view) in enumerate(CELLS):
        body = BODIES[shape]
        for k, seed in enumerate(SEEDS):
            for m, method in enumerate(METHODS):
                filename = root / key(seed, method, shape, view) / "trajectory.npz"
                with np.load(filename, allow_pickle=False) as t:
                    pose = t["pose"].astype(float)
                    states[i, k, :, m] = flags(*pose_errors(cases, shape, pose))
                    center = pose[..., :2] + planar(body.com, pose[..., 2])
                    frames = np.concatenate([t["pusher"], center, pose[..., 2:]], axis=-1)
                    data[i, k, :, m] = encode(frames)
    return data, states


def render(cases, first, holds, records, states, summary):
    data = dict(
        cases=cases.astype(float).round(7).tolist(),
        seeds=SEEDS,
        names=list(BODIES),
        views=list(CAMERAS),
        methods=METHODS,
        bodies=[dict(boxes=b.boxes.tolist(), com=b.com.tolist()) for b in BODIES.values()],
        matrix=[cam.projection().tolist() for cam in CAMERAS.values()],
        entry=first.ravel().tolist(),
        holds=holds.ravel().tolist(),
        inside=states.ravel().tolist(),
        joint=[summary["panels"]["joint"]["arms"][m]["rate_pct"] for m in METHODS],
        cells=[
            [summary["cells"][f"{s}_{v}"]["arms"][m]["solved"] for m in METHODS] for s, v in CELLS
        ],
    )
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return template.replace("__DATA__", payload).replace(
        "__TRACKS__",
        base64.b64encode(np.ascontiguousarray(records, dtype="<u2").tobytes()).decode("ascii"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path, default=RAW)
    p.add_argument("--out", type=Path, default=Path("reports/Fiber-JEPA-transfer.html"))
    a = p.parse_args()
    check(root=a.traces)
    first, hold, _ = decode((BASE / "trials.csv").read_text(), (BASE / "visual.csv").read_text())
    cases = load_cases()
    doc = render(cases, first, hold, *pack(a.traces, cases), read(BASE / "summary.json"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as output:
        output.write(doc)
    print(a.out)


if __name__ == "__main__":
    main()
