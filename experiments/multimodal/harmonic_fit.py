"""Freeze the direction probe from written and motor queries before scoring any new cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, encode_text, load_checkpoint
from fiber.multimodal.signals import Memory
from fiberjepa import harmonics

from . import compass, plane_fit
from . import harmonic_world as hw
from . import transfer_eval as previous
from .download import digest
from .harmonic_world import ROOT
from .robot_data import ensure, store

LOCK = Path("benchmarks/multimodal/frozen/harmonic.json")
PENALTY = 0.01


def repeat(scene, count):
    return Memory(*(v.repeat_interleave(count, 0) for v in scene))


def scene_for(pack, rgb, state):
    cfg = pack.calibration["tworoom"]
    current = cfg.normalize("state", state)
    return pack.model.observe({"rgb": Signal.now(rgb), "state": Signal.now(current)}), current


def anchors():
    return np.concatenate((hw.room.AXES, hw.old.headings()[::2]))


def solve(x):
    ensure(x.shape == (128, 12, 192), "Missing sensor or development scene")
    y = np.tile(anchors(), (len(x), 1))
    return harmonics.Heading.fit(torch.from_numpy(x.reshape(-1, 192)), torch.from_numpy(y), PENALTY)


@torch.inference_mode()
def fit(name):
    pack = load_checkpoint(Path("models/multimodal") / (name + ".pt"), device="cpu")
    net = pack.model
    with np.load(plane_fit.DEV, allow_pickle=False) as w:
        state = torch.from_numpy(w["state"]).repeat_interleave(2, 0)
        rgb = torch.from_numpy(w["images"]).flatten(0, 1)
    text = net.target({"text": Signal.now(encode_text(compass.WORDS, device="cpu"))})
    programs = torch.tensor(hw.old.headings()[::2])[:, None].expand(8, 8, 2)
    features = []
    for i in range(0, len(rgb), 32):
        s = slice(i, i + 32)
        env, _ = scene_for(pack, rgb[s], state[s])
        b = len(rgb[s])
        t = compass.forecast(net, repeat(env, 4), text.expand(b, -1, -1))
        a = compass.forecast(net, env, programs.expand(b, -1, -1, -1), True)
        features.append(torch.cat((t["decoder"], a["decoder"]), 1).numpy())
    x = np.concatenate(features)
    head = solve(x)
    store(
        ROOT / "axes" / (name + ".npz"),
        states=x,
        weight=head.weight.numpy(),
        bias=head.bias.numpy(),
    )


def verify(write=False):
    previous.verify()
    paths = [ROOT / (s + ".npz") for s in ("circle", "doors")]
    with np.load(paths[0], allow_pickle=False) as c, np.load(paths[1], allow_pickle=False) as w:
        hw.verify(w, c)
    spec = dict(
        inputs={str(p): digest(p) for p in paths},
        dev=digest(plane_fit.DEV),
        penalty=PENALTY,
        parent=digest(previous.LOCK),
        coefficients={},
        code={
            "op": digest(harmonics.__file__),
            "test": digest(Path(__file__).with_name("harmonic_eval.py")),
            "world": digest(hw.__file__),
            "fit": digest(__file__),
        },
    )
    if write:
        ensure(not LOCK.exists() and not (ROOT / "out").exists(), "Scoring already started")
    for name in compass.NAMES:
        if write:
            fit(name)
        path = ROOT / "axes" / (name + ".npz")
        spec["coefficients"][name] = digest(path)
        with np.load(path, allow_pickle=False) as d:
            q = solve(d["states"])
            np.testing.assert_allclose(q.weight.numpy(), d["weight"], atol=1e-9, rtol=0)
            np.testing.assert_allclose(q.bias.numpy(), d["bias"], atol=1e-9, rtol=0)
    if write:
        LOCK.write_text(json.dumps(spec, sort_keys=True, indent=2) + "\n")
    ensure(json.loads(LOCK.read_text()) == spec, "Modified study")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    torch.set_num_threads(1)
    verify(p.parse_args().write)
