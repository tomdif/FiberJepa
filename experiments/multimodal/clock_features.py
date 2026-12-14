"""Extract one- and two-step chords before any timing labels are consulted."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal
from fiber.multimodal.signals import parse
from fiberjepa import clock

from ..packing import kinetic, press
from ..packing import protocol as p
from . import tempo_capture as old
from . import tempo_sensors as sensors

ROOT = Path("results/multimodal/clock")
FOLDER = ROOT / "chords"
INPUTS = ("wrist", "video", "xyz", "pixels", "absolute")
OLD = ("teach", "new", "turn")
NEW = ("reference", "angle", "pace", "both", "arc")


@torch.inference_mode()
def extract(net, arm, frames):
    n, t = frames.shape[:2]
    rgb = Signal.now(torch.from_numpy(frames).flatten(0, 1))
    a = arm[:, old.WARM :]
    x, seen, _ = kinetic.fields(a.reshape(n * t, 19))
    seen[:, 3:] = False
    z = net.calibration["cube"].normalize("state", x).masked_fill(~seen, 0)
    state = Signal(z[:, None], channels=seen[:, None])
    readings = []
    for k, s in (("state", state), ("rgb", rgb)):
        vals, ok = net.world.encoder.sensors.content(k, parse(k, s))
        p.check(bool(ok.all()), "Absent patch")
        readings.append(vals.reshape(n, t, -1).numpy())
    pix = frames.reshape(n, t, -1).astype(np.float64)
    d = [clock.changes(y) for y in (*readings, a[:, :, 12:15], pix)]
    d.append(tuple(np.abs(pix[:, lag:] - pix[:, :-lag]).sum(-1) for lag in (1, 2)))
    return np.stack([item[0] for item in d]), np.stack([item[1] for item in d])


def save(split, ids, observations):
    file = FOLDER / f"{split}.npz"
    one, two = [np.stack(x, axis=1) for x in zip(*observations, strict=True)]
    values = dict(seeds=ids, one=one, two=two)
    if file.exists():
        with np.load(file, allow_pickle=False) as f:
            for k, v in values.items():
                if k == "seeds":
                    np.testing.assert_array_equal(f[k], v)
                else:
                    np.testing.assert_allclose(f[k], v, atol=2e-4, rtol=2e-5)
    else:
        FOLDER.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as f:
            np.savez_compressed(f, **values)
    print(split, len(ids), p.digest(file), flush=True)


def read(split):
    if split in OLD:
        ids = old.seeds()[split]
    elif split in NEW:
        from . import clock_reaches

        ids = clock_reaches.seeds()
    else:
        raise ValueError("Unknown split")
    with np.load(FOLDER / f"{split}.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["seeds"], ids)
        a, b = f["one"], f["two"]
    n = 4 if split == "teach" else 6
    p.check(
        a.shape == (len(INPUTS), len(ids), n, old.STEPS) and b.shape == a[..., :-1].shape,
        "Unexpected history",
    )
    result = {}
    for key, x, y in zip(INPUTS, a, b, strict=True):
        result[key] = clock.fractions(x)
        result[key + "_power"] = clock.fractions(x, y)
    return result


def run(split):
    net = press.system()
    if split in OLD:
        ids = old.seeds()[split]
        runs = (sensors.verify(split, j) for j in range(len(ids)))
    elif split in NEW:
        from . import clock_reaches

        clock_reaches.verify()
        ids = clock_reaches.seeds()
        runs = (clock_reaches.view(split, j) for j in range(len(ids)))
    else:
        raise ValueError("Unknown data")
    y = []
    for j, row in enumerate(runs, 1):
        y.append(extract(net, row["arm"], row["rgb"]))
        if j % 32 == 0:
            print(split, j, flush=True)
    save(split, ids, y)
    read(split)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("splits", nargs="+", choices=(*OLD, *NEW))
    for s in q.parse_args().splits:
        run(s)
