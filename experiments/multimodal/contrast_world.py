"""New independent two-cue starts with per-episode channel mixing and camera jitter."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import contrast_fit as fit
from .download import digest
from .robot_data import ensure, store

base = fit.ev.world
ROOT = fit.ROOT
BANK = ROOT / "scenes.npz"
SEED = 34103612
SHIFTS = ("original", "rotated", "monochrome", "camera", "noisy")
RADIUS = 3


def design():
    w = base.design(SEED)
    # Center a rotated RGB cube inside the unit color volume. The same
    # transform is applied to the entire image and both observations.
    rng = np.random.default_rng(SEED + 1)
    q, r = np.linalg.qr(rng.standard_normal((base.SIZE, 3, 3)))
    q *= np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None]
    shift = rng.uniform(-0.08, 0.08, (base.SIZE, 3))
    possible = np.array(
        [
            (i, j)
            for i in range(-RADIUS, RADIUS + 1)
            for j in range(-RADIUS, RADIUS + 1)
            if (i, j) != (0, 0)
        ]
    )
    jitter = possible[rng.integers(len(possible), size=base.SIZE)]
    w.update(rotation=q.astype(np.float32), bias=shift.astype(np.float32), jitter=jitter)
    return w


def displace(x, offsets):
    n, h, w, _ = x.shape
    y, z = offsets.T
    rows = (np.arange(h)[None] - y[:, None]).clip(0, h - 1)
    cols = (np.arange(w)[None] - z[:, None]).clip(0, w - 1)
    return x[np.arange(n)[:, None, None], rows[:, :, None], cols[:, None, :]]


def transform(w, mode):
    if mode == "original":
        return w["images"]
    if mode == "monochrome":
        return base.transform(w["images"], "mono")
    ensure(mode in SHIFTS, "Wrong appearance")
    out = []
    rng = np.random.default_rng(SEED + 2)
    for i in range(0, base.SIZE, 128):
        ix = slice(i, i + 128)
        x = w["images"][ix].astype(np.float32) - 127.5
        y = np.einsum("nabij,njk->nabik", x, w["rotation"][ix]) * 0.48
        z = y + 127.5 + 255 * w["bias"][ix, None, None, None]
        ensure(z.min() >= 0 and z.max() <= 255, "Color gamut")
        if mode == "camera":
            z[:, 1] = displace(z[:, 1], w["jitter"][ix])
        elif mode == "noisy":
            z += rng.normal(0, 2.0, z.shape).astype(np.float32)
        out.append(z.round().clip(0, 255).astype(np.uint8))
    return np.concatenate(out)


def check(d):
    for k, v in design().items():
        if v.dtype.kind == "f":
            np.testing.assert_allclose(d[k], v, rtol=0, atol=1e-6)
        else:
            np.testing.assert_array_equal(d[k], v)
    prior = base.read()
    ensure(not np.intersect1d(d["seed"], prior["seed"]).size, "Repeated reset seed")
    ensure(
        len(np.unique(np.concatenate([d["start"], prior["start"]]), axis=0)) == 2 * base.SIZE,
        "Repeated start",
    )
    np.testing.assert_allclose(
        d["trajectory"], d["start"][:, None] + 5 * d["commands"].cumsum(1), rtol=0, atol=0.00015
    )
    ensure(
        d["images"].shape == (base.SIZE, 2, 64, 64, 3) and d["images"].dtype == np.uint8,
        "Missing observations",
    )


def read():
    record = json.loads(BANK.with_suffix(".json").read_text())
    ensure(
        record["code"] == digest(__file__)
        and record["bank"] == digest(BANK)
        and record["repeats"] == 2,
        "Changed camera scenes",
    )
    with np.load(BANK, allow_pickle=False) as f:
        d = dict(f)
    check(d)
    return d


def collect():
    from stable_worldmodel.envs.two_room import env

    w = design()
    a = base.observe(w, base.environment())
    b = base.observe(w, base.environment())
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    w.update(a)
    check(w)
    store(BANK, **w)
    meta = dict(
        code=digest(__file__), bank=digest(BANK), repeats=2, environment=digest(env.__file__)
    )
    BANK.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    read()
    print(meta)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
