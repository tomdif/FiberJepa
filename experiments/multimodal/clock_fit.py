"""Fit the same duration and shape readout on different types of measurements."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fiberjepa import clock, tempo

from ..packing import protocol as p
from . import clock_features as src
from . import tempo_rate as rate
from . import tempo_request as language

MODEL = Path("models/multimodal/clock.npz")
# All fits use only the 64 original teaching starts. Name, teaching streams.
FITS = {
    "shared": ("video_power", "wrist_power"),
    "shared_plain": ("video", "wrist"),
    "camera": ("video_power",),
    "camera_plain": ("video",),
    "wrist": ("wrist_power",),
    "raw": ("pixels_power", "xyz_power"),
    "raw_plain": ("pixels", "xyz"),
    "absolute": ("absolute", "xyz"),
    "pixels_only": ("pixels",),
    "absolute_only": ("absolute",),
    "coordinates": ("xyz",),
}
# Read only the indicated signal. A clock can be evaluated with either modality.
READ = {
    "shared": ("shared", "video_power"),
    "shared_wrist": ("shared", "wrist_power"),
    "no_scale": ("shared", "video_power"),
    "no_power": ("shared_plain", "video"),
    "camera": ("camera", "video_power"),
    "camera_plain": ("camera_plain", "video"),
    "wrist": ("wrist", "wrist_power"),
    "wrist_to_video": ("wrist", "video_power"),
    "video_to_wrist": ("camera", "wrist_power"),
    "raw": ("raw", "pixels_power"),
    "raw_plain": ("raw_plain", "pixels"),
    "absolute": ("absolute", "absolute"),
    "pixels_only": ("pixels_only", "pixels"),
    "absolute_only": ("absolute_only", "absolute"),
    "coordinates": ("coordinates", "xyz"),
}
DETAIL = tuple("previous_" + str(s) for s in rate.SEEDS)


def fits():
    d = src.read("teach")
    return {
        k: clock.QuantileClock.fit(np.concatenate([d[m] for m in inputs]))
        for k, inputs in FITS.items()
    }


def load():
    with np.load(MODEL, allow_pickle=False) as f:
        p.check(
            sorted(f) == sorted(a + "_" + b for a in FITS for b in ("weight", "bias")), "Weights"
        )
        return {a: clock.QuantileClock(f[a + "_weight"], f[a + "_bias"]) for a in FITS}


def verify():
    models = load()
    for k, ref in fits().items():
        for attr in ("weight", "bias"):
            np.testing.assert_allclose(
                getattr(models[k], attr), getattr(ref, attr), atol=1e-8, rtol=1e-8
            )
    return p.digest(MODEL)


def decisions(split):
    models = load()
    d = src.read(split)
    y = {
        name: models[trained].read(d[view], relative=name != "no_scale")
        for name, (trained, view) in READ.items()
    }
    prior = language.reference()
    for name, seed in zip(DETAIL, rate.SEEDS, strict=True):
        v = rate.apply(rate.load("detail", seed), d["video"])
        xy = prior.encode(tempo.moments(v))
        y[name] = clock.Estimate(16 - 4 * xy[..., 0], xy[..., 1], prior.choice(xy))
    return y


def main(write):
    if write:
        packet = {
            k + "_" + key: getattr(m, key) for k, m in fits().items() for key in ("weight", "bias")
        }
        MODEL.parent.mkdir(exist_ok=True, parents=True)
        with MODEL.open("xb") as f:
            np.savez_compressed(f, **packet)
    print(verify())
    for s in ("new", "turn"):
        v = decisions(s)
        print(s, {k: int((a.code == np.arange(6)).sum()) for k, a in v.items()})


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    main(**vars(q.parse_args()))
