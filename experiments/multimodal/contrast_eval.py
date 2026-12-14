"""Test appearance calibration on fresh starts with no condition metadata at inference."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from fiber.multimodal import load_checkpoint
from fiberjepa import contrast, registration

from . import contrast_world as world
from .download import digest
from .robot_data import ensure, store

fit = world.fit
ev = fit.ev
ROOT = world.ROOT
OUT = ROOT / "out"
LOCK = ev.LOCK.with_name("contrast.json")
METHODS = (
    "mapped",
    "unchanged",
    "no_alignment",
    "separate",
    "no_correction",
    "continuous",
    "prior_continuous",
    "written",
    "wrong_voice",
    "wrong_demo",
    "correct_word",
    "known_demo",
)
TRIALS = (
    "unchanged",
    "no_alignment",
    "separate",
    "continuous",
    "prior_continuous",
    "wrong_voice",
    "wrong_demo",
)
REPLAY = ("mapped", "unchanged", "separate", "continuous")
N = ev.B


def seal(write=False):
    base = ev.seal()
    world.read()
    fit.read()
    entries = [
        __file__,
        world.__file__,
        registration.__file__,
        fit.__file__,
        contrast.__file__,
        fit.REF,
        fit.REF.with_suffix(".json"),
        world.BANK,
        world.BANK.with_suffix(".json"),
        *(ev.OUT / (k + ".npz") for k in ev.data.NAMES),
    ]
    meta = dict(
        earlier=base,
        checksums=[digest(f) for f in entries],
        shifts=list(world.SHIFTS),
        methods=list(METHODS),
        controls=list(TRIALS),
        execute=list(REPLAY),
    )
    if write:
        ensure(not OUT.exists() and not LOCK.exists(), "Already started")
        LOCK.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    ensure(meta == json.loads(LOCK.read_text()), "Changed contrast study")
    return digest(LOCK)


def reference(name, w):
    d = ev.load(name, world.base.read())
    ix = np.argsort(world.base.design()["permutation"])[w["permutation"]]
    return dict(
        voice=d["voice_full"][ix], word=d["word"][ix], subject=d["subject"][ix], named=d["named"]
    )


def preprocess(images, device):
    b, c, matrix = [x.to(device) for x in fit.read()]
    normal = []
    single = []
    shifts = []
    control = []
    for start in range(0, len(images), ev.data.BLOCK):
        x = torch.as_tensor(images[start : start + ev.data.BLOCK], device=device).float() / 255
        aligned, s = registration.stabilize(x)
        shifts.append(s.cpu().numpy())
        for source, bank in ((aligned, normal), (x, single)):
            t, _, _ = contrast.encode(source)
            processed = contrast.restore(t, b, c).mul(255).round().clamp(0, 255).byte()
            bank.append(processed.cpu().numpy())
            if bank is normal:
                direct = contrast.moments(t).double() @ matrix
                control.append(direct.float().cpu().numpy())
    return tuple(np.concatenate(a) for a in (normal, single, shifts, control))


def programs(z, d, w):
    # The mapped arm uses the same frozen command potential for vision
    # and speech. The known four-way word set supplies the quantizer.
    v = d["voice"]
    voice = ev.nearest(v)
    picture = z["image"]
    named = d["word"]
    pairs = [
        (picture, voice),
        (z["before"], voice),
        (z["still"], voice),
        (z["control"], voice),
        (z["simpler"], voice),
        (picture, v),
        (z["before"], v),
        (picture, d["named"][named]),
        (picture, np.roll(voice, 1, axis=0)),
        (np.roll(picture, 1, axis=0), voice),
        (picture, ev.AXES[named % 4]),
        (w["commands"].mean(1), voice),
    ]
    ensure(len(pairs) == len(METHODS), "Changed comparison")
    return np.stack([ev.add(x, y) for x, y in pairs])


def unpack(data, k):
    return {v[len(k) + 1 :]: a for v, a in data.items() if v.startswith(k + "_")}


def check(d, name, w):
    source = reference(name, w)
    for k, a in source.items():
        np.testing.assert_array_equal(d[k], a)
    for k in world.SHIFTS:
        z = unpack(d, k)
        ensure(
            z["actions"].shape == (len(METHODS), N, 2)
            and z["camera"].shape == (N, 2)
            and abs(z["camera"]).max() <= world.RADIUS,
            "Bad shapes",
        )
        ensure(
            np.linalg.norm(z["actions"], axis=-1).max() <= world.base.MAX_SPEED + 1.0e-6,
            "Speed limit",
        )
        np.testing.assert_allclose(z["actions"], programs(z, d, w), atol=1e-6, rtol=0)


@torch.inference_mode()
def run(device):
    ev.data.precise(device)
    w = world.read()
    cache = {}
    for name in ev.data.NAMES:
        net = load_checkpoint(ev.data.MODELS / (name + ".pt"), device=device).model
        chart = ev.readouts(name)
        cache[name] = (net, chart, reference(name, w))
    for k in world.SHIFTS:
        images = world.transform(w, k)
        normal, single, shifts, control = preprocess(images, device)
        for name, (net, chart, d) in cache.items():
            z = dict(camera=shifts, control=control)
            for code, arr in (("image", normal), ("before", images), ("still", single)):
                if code == "still" and np.array_equal(normal, arr):
                    z[code] = z["image"]
                    continue
                x = ev.features(net, "rgb", arr.reshape(-1, 64, 64, 3), device).unflatten(0, (N, 2))
                p = chart["full"](x).numpy()
                z[code] = p[:, 1] - p[:, 0]
                if code == "image":
                    q = chart["raw"](x).numpy()
                    z["simpler"] = q[:, 1] - q[:, 0]
            z["actions"] = programs(z, d, w)
            d.update({k + "_" + v: a for v, a in z.items()})
            print(k, name, flush=True)
    for name, (_, _, d) in cache.items():
        check(d, name, w)
        dest = OUT / (name + ".npz")
        store(dest, **d)
        rec = dict(lock=digest(LOCK), file=digest(dest))
        dest.with_suffix(".json").write_text(json.dumps(rec, indent=2) + "\n")
        print(name, rec, flush=True)


def load(name, w):
    dest = OUT / (name + ".npz")
    ensure(
        json.loads(dest.with_suffix(".json").read_text())
        == dict(lock=digest(LOCK), file=digest(dest)),
        "Bad predictions",
    )
    with np.load(dest, allow_pickle=False) as f:
        d = dict(f)
    check(d, name, w)
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true")
    g.add_argument("--eval", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    print("Lock", seal(a.write))
    if a.eval:
        run(torch.device(a.device))
