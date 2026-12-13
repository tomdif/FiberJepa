"""Separate image reading from the prediction of position and rotation on pilot pushes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber import combined, harmonic, placement, rollout
from fiber.shared.interface import images

from . import silhouette_pilot as pilot
from .transcript import FITS, check, emit, sha
from .transfer import setup

FILE = Path("benchmarks/shared/silhouettes/contact.json")


def turn(z):
    return np.arctan2(z[..., 5], z[..., 4])


def degrees(diff):
    return np.rad2deg(np.abs(np.arctan2(np.sin(diff), np.cos(diff))))


def compare(lens, rows, rgb):
    x, g = [torch.from_numpy(images(q)) for q in rgb.transpose((1, 0, 2, 3, 4))]
    v = lens.read(x, g)
    bank = torch.zeros(len(rows), 1, 25, 5)
    bank[:, 0, :, :2] = torch.tensor([q["path"] for q in rows], dtype=torch.float32)
    future = placement.predicted(lens.local, v, torch.zeros(len(rows), 5, 5), bank)[
        :, 0, -1
    ].numpy()
    future = future.astype(np.float64)
    expected = v.goal.numpy().astype(np.float64)
    observed = turn(expected) - turn(v.state.numpy())
    actual = np.array([q["goal"][4] - q["initial"][4] for q in rows])
    pose_error = degrees(observed - actual)
    yaw_error = degrees(turn(future) - turn(expected))
    position = np.linalg.norm(future[:, :4] - expected[:, :4], axis=-1) * 256
    primary = np.linalg.norm(future[:, :2] - expected[:, :2], axis=-1) * 256
    block = np.linalg.norm(future[:, 2:4] - expected[:, 2:4], axis=-1) * 256
    check(v.active.shape == (len(rows),) and np.isfinite(future).all(), "Pilot forecast")
    return dict(
        pose_error=pose_error,
        angle=yaw_error,
        pusher=primary,
        block=block,
        position=position,
        confidence=v.certainty.numpy(),
        endpoint=(position < 20) & (yaw_error < 20),
    )


@torch.inference_mode()
def run():
    setup()
    results = {}
    for s in FITS:
        original = combined.controller(f"models/hindsight/hindsight_{s}.pt").policy
        current = rollout.controller(f"models/rollout/restart_extra_{s}.pt").policy
        for name in pilot.cases.SHAPES:
            rows, rgb = pilot.inputs(name)
            for k in ("original", "continued", "aligned"):
                lens = original.lens if k == "original" else current.lens
                if k == "aligned":
                    import copy

                    lens = harmonic.install(copy.deepcopy(lens))
                stats = compare(lens, rows, rgb)
                results[f"{name}_{k}_{s}"] = {
                    key: np.round(values.astype(float), 6).tolist() for key, values in stats.items()
                }
    return dict(pilot=sha(pilot.PILOT.read_bytes()), records=results)


def overview(data):
    results = data["records"]
    summary = {}
    for name in pilot.cases.SHAPES:
        summary[name] = {}
        for k in ("original", "continued", "aligned"):
            rows = [results[f"{name}_{k}_{s}"] for s in FITS]
            avg = {key: round(float(np.mean([r[key] for r in rows])), 3) for key in rows[0]}
            summary[name][k] = avg
    check(
        len(results) == 27
        and data["pilot"] == "bca03929b4610dbf1c84ce0a584b008def03dd9f0e284e2dcd437f26c7008cd7",
        "Pilot identity",
    )
    for k, r in results.items():
        check(
            set(r)
            == {"endpoint", "pose_error", "angle", "position", "pusher", "block", "confidence"},
            "Metrics",
        )
        for key, v in r.items():
            a = np.array(v)
            check(a.shape == (32,) and np.isfinite(a).all() and a.min() >= 0, "Invalid pilot")
            if key in ("angle", "pose_error"):
                check(a.max() <= 180, "Angles")
            if key == "confidence":
                check(a.max() <= 1, "Reliability")
            if key == "endpoint":
                check(set(v) <= {0, 1}, "Endpoint comparison")
        check(
            np.allclose(np.hypot(r["pusher"], r["block"]), r["position"], rtol=0, atol=2e-5),
            "Position",
        )
        check(
            np.array_equal(
                (np.array(r["position"]) < 20) & (np.array(r["angle"]) < 20), r["endpoint"]
            ),
            "Endpoint",
        )
        if "aligned" in k and not k.startswith("short_"):
            check(r == results[k.replace("aligned", "continued")], "Unexpected effect on pilot")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["inspect", "record", "verify", "rebuild"])
    opt = p.parse_args()
    data = json.loads(FILE.read_text()) if opt.mode == "verify" else run()
    for name, stats in overview(data).items():
        print(name, stats)
    if opt.mode == "record":
        FILE.parent.mkdir(exist_ok=True, parents=True)
    if opt.mode != "inspect":
        emit(FILE, data, opt.mode == "record")
