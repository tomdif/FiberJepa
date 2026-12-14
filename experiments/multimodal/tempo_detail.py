"""Measure movement before pooling, while spatial features remain separate."""

from __future__ import annotations

import argparse

import numpy as np
import torch

from fiber.multimodal import Signal
from fiber.multimodal.signals import parse
from fiberjepa import tempo

from ..packing import kinetic, press
from ..packing import protocol as p
from . import tempo_capture as data
from . import tempo_sensors as sensors

ROOT = data.ROOT / "detail"
SOURCES = ("wrist", "video")
NORMS = ("L1", "L2")


def mass(x):
    delta = np.abs(np.diff(np.asarray(x, dtype=np.float64), axis=-2)).sum(-1)
    if np.any(delta.sum(-1) <= 0):
        raise ValueError("No movement")
    return delta / delta.sum(-1, keepdims=True)


@torch.inference_mode()
def local(model, d):
    n, t = d["rgb"].shape[:2]
    rgb = Signal.now(torch.from_numpy(d["rgb"]).flatten(0, 1))
    a = d["arm"][:, data.WARM :]
    x, seen, _ = kinetic.fields(a.reshape(n * t, 19))
    seen[:, 3:] = False
    z = model.calibration["cube"].normalize("state", x).masked_fill(~seen, 0)
    state = Signal(z[:, None], channels=seen[:, None])
    out = []
    for k, u in [("state", state), ("rgb", rgb)]:
        vals, ok = model.world.encoder.sensors.content(k, parse(k, u))
        p.check(bool(ok.all()), "Missing sensor")
        out.append(vals.reshape(n, t, -1).numpy())
    pix = d["rgb"].reshape(n, t, -1)
    return np.stack([[mass(x), tempo.progress(x)] for x in [*out, pix]])


def load(split):
    with np.load(ROOT / f"{split}.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["seeds"], data.seeds()[split])
        np.testing.assert_array_equal(f["codes"], data.SPLITS[split][-1])
        x = f["changes"]
    n, *_, codes = data.SPLITS[split]
    p.check(
        x.shape == (n, 3, 2, len(codes), data.STEPS) and np.all(x >= 0), "Invalid local distances"
    )
    np.testing.assert_allclose(x.sum(-1), 1.0, atol=1e-12, rtol=0)
    return {
        (sensor, norm): x[:, i, j]
        for i, sensor in enumerate((*SOURCES, "pixels"))
        for j, norm in enumerate(NORMS)
    }


def run(split):
    if split in ("new", "turn"):
        from . import tempo_lock

        tempo_lock.verify()
    model = press.system()
    n, *_, codes = data.SPLITS[split]
    x = np.stack([local(model, sensors.verify(split, i)) for i in range(n)])
    ROOT.mkdir(parents=True, exist_ok=True)
    file = ROOT / f"{split}.npz"
    if file.exists():
        with np.load(file, allow_pickle=False) as f:
            np.testing.assert_allclose(f["changes"], x, atol=2e-5, rtol=0)
    else:
        np.savez_compressed(file, seeds=data.seeds()[split], codes=codes, changes=x)
    load(split)
    print(split, n, flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("splits", choices=data.SPLITS, nargs="+")
    for part in q.parse_args().splits:
        run(part)
