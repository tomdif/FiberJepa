"""Compute clocks on independently encoded real observations of simulated motion."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiber.multimodal import Signal
from fiberjepa import tempo

from ..packing import kinetic, press
from ..packing import protocol as p
from . import tempo_capture as data

ROOT = data.ROOT / "streams"
METRICS = ("arc", "energy", "chord")
INPUTS = ("xyz", "pixels", "wrist", "video", "wrist_key", "video_key")


def verify(split, j):
    path = data.file(split, j)
    n = len(data.SPLITS[split][-1])
    proof = json.loads(path.with_suffix(".json").read_text())
    p.check(
        proof
        == dict(
            sha256=p.digest(path),
            images=n * (data.STEPS + 1),
            commands=n * (data.WARM + data.STEPS),
            recomputed=j % 8 == 0,
        ),
        "Replay receipt",
    )
    return data.read(split, j)


@torch.inference_mode()
def encode(system, d):
    rgb = torch.from_numpy(d["rgb"])
    n, t = rgb.shape[:2]
    arm = d["arm"][:, data.WARM :]
    x, seen, _ = kinetic.fields(arm.reshape(n * t, 19))
    seen[:, 3:] = False
    z = system.calibration["cube"].normalize("state", x).masked_fill(~seen, 0)
    history = dict(
        video={"rgb": Signal.now(rgb.flatten(0, 1))},
        wrist={"state": Signal(z[:, None], channels=seen[:, None])},
    )
    out = dict(pixels=rgb.reshape(n, t, -1).numpy(), xyz=arm[:, :, 12:15])
    for name, signals in history.items():
        mem = system.world.observe(signals)
        out[name] = mem.slots.reshape(n, t, -1).numpy()
        out[name + "_key"] = system.world.encoder.embed(mem).reshape(n, t, -1).numpy()
    return out


def weights(system, d):
    obs = encode(system, d)
    return np.stack([[tempo.progress(obs[k], method=m) for m in METRICS] for k in INPUTS])


def load(split):
    path = ROOT / f"{split}.npz"
    with np.load(path, allow_pickle=False) as f:
        packet = dict(f)
    for key, x in dict(
        sensors=INPUTS,
        rules=METRICS,
        codes=data.SPLITS[split][-1],
        seeds=data.seeds()[split],
        model=kinetic.SHA,
    ).items():
        np.testing.assert_array_equal(packet[key], x)
    x = packet["weights"]
    p.check(
        x.shape
        == (len(packet["seeds"]), len(INPUTS), len(METRICS), len(packet["codes"]), data.STEPS)
        and np.all(np.isfinite(x))
        and np.all(x >= 0),
        "Record layout",
    )
    np.testing.assert_allclose(x.sum(-1), 1.0, atol=1e-12, rtol=0)
    return {
        (name, method): x[:, i, j]
        for i, name in enumerate(INPUTS)
        for j, method in enumerate(METRICS)
    }


def run(split):
    if split in ("new", "turn"):
        from . import tempo_lock

        tempo_lock.verify()
    model = press.system()
    n, *_, codes = data.SPLITS[split]
    records = []
    for i in range(n):
        records.append(weights(model, verify(split, i)))
        if (i + 1) % 16 == 0:
            print(split, i + 1, n, flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    target = ROOT / f"{split}.npz"
    packet = dict(
        model=kinetic.SHA,
        weights=np.stack(records),
        sensors=INPUTS,
        rules=METRICS,
        codes=codes,
        seeds=data.seeds()[split],
    )
    if target.exists():
        with np.load(target, allow_pickle=False) as f:
            for k, a in packet.items():
                if k == "weights":
                    np.testing.assert_allclose(f[k], a, atol=2e-5, rtol=0)
                else:
                    np.testing.assert_array_equal(f[k], a)
    else:
        np.savez_compressed(target, **packet)
    load(split)


def pilot():
    teach = load("teach")
    check = load("check")
    basis = tempo.Directions(tempo.moments(teach["xyz", "arc"]).mean(0))
    print("Wrist reference", basis.centers.round(4).tolist())
    for pair, x in check.items():
        v = tempo.moments(x)
        scaled = tempo.Directions(tempo.moments(teach[pair]).mean(0))
        print(
            *pair,
            *[int((b.choice(b.encode(v)) == data.SEEN).sum()) for b in (basis, scaled)],
            "of",
            v.shape[0] * v.shape[1],
            "code centers",
            basis.encode(v).mean(0).round(2).tolist(),
        )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("splits", nargs="+", choices=(*data.SPLITS, "pilot"))
    for s in q.parse_args().splits:
        if s == "pilot":
            pilot()
        else:
            run(s)
