"""Validate the contact-only updates and expose fixed controllers for the two evaluations."""

from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
import torch

from fiber import adaptation, harmonic, silhouette, unified_v2
from fiber.registration import Registered
from fiber.silhouette import MODES, STEPS

from . import silhouette_cache as cache
from . import silhouette_fit as training
from . import v2_fit
from .challenge import digest
from .loop_bench import identical
from .transcript import FITS, check, emit, read, sha
from .transfer import setup

METHODS = ("v2", "reader", *MODES)
MANIFEST = cache.HOME / "fits.json"
DIRECT = cache.HOME / "forecast.json"


def source(k, s):
    check(k in METHODS and s in FITS, "No such fit")
    return training.file(k, s) if k in MODES else v2_fit.path(s)


def make(k, s, interval, files, device="cpu"):
    path = source(k, s)
    check(digest(path) == files[str(path)], "Wrong weights")
    if k == "reader":
        p = unified_v2._planner(path, device, interval)
        harmonic.install(getattr(p, "actor", p).lens)
        p.meta["correct_angle"] = True
        model = Registered(adaptation.wrap(p, p.meta["v2_spec"]["estimator"]))
    else:
        api = unified_v2 if k == "v2" else silhouette
        model = api.controller(path, device, interval=interval)
    m = model.meta
    check(
        model.step == interval
        and m["ckpt"] == files[str(path)]
        and m["seed"] == s
        and m["updates"] == 80096 + STEPS * (k in MODES)
        and m["parameters"] == 3588993
        and m["calibration_values"] == 1464
        and m["forecasts"] == 641
        and m["v2_spec"]["estimator"] == "discount",
        "Inconsistent model",
    )
    if k in MODES:
        check(m["shape_spec"]["mode"] == k, "Wrong continuation")
    return model


def check_tensors(base, packet):
    silhouette.validate(packet)
    check(set(packet) == set(base) | {"shape_spec"}, "Model contents")
    for name, v in base.items():
        if name not in ("model", "steps", "step", "stages"):
            check(identical(v, packet[name]), "Unexpected change to " + name)
    check(set(packet["model"]) == set(base["model"]), "Layer names")
    moved = 0
    for key, before in base["model"].items():
        after = packet["model"][key]
        check(before.shape == after.shape and before.dtype == after.dtype, "Changed architecture")
        if key.startswith(training.KEY) and not key.endswith(".omega"):
            check(torch.isfinite(after).all(), "Invalid parameter")
            moved += int((before != after).sum())
        else:
            check(torch.equal(before, after), "Updates outside local layers")
    check(0 < moved <= 102500, "Wrong number of updated parameters")
    return moved


def record(write):
    rows = {}
    for seed in FITS:
        earlier = source("v2", seed)
        base = torch.load(earlier, map_location="cpu", weights_only=True)
        unified_v2.validate(base)
        rows[str(earlier)] = dict(ckpt=digest(earlier))
        for k in MODES:
            path = source(k, seed)
            packet = torch.load(path, map_location="cpu", weights_only=True)
            n = check_tensors(base, packet)
            rows[str(path)] = dict(ckpt=digest(path), changed=n, spec=packet["shape_spec"])
    emit(MANIFEST, dict(weights=rows), write)


def digest_array(x):
    return sha(np.ascontiguousarray(x).tobytes())


@lru_cache
def files():
    doc = read(MANIFEST)["weights"]
    previous = v2_fit.audit()["weights"]
    check(set(doc) == {str(source(k, s)) for k in METHODS for s in FITS}, "Checkpoint set")
    check(len({q["ckpt"] for q in doc.values()}) == 12, "Distinct checkpoints")
    cache.verify()
    sources = training.sources()
    for seed in FITS:
        origin = str(source("v2", seed))
        parent = previous[origin]["ckpt"]
        check(doc[origin] == {"ckpt": parent}, "Parent")
        matched = None
        draw = np.random.default_rng(61435617 + seed).random((STEPS, training.SLOTS))
        uniform = digest_array(draw)
        for k in MODES:
            row = doc[str(source(k, seed))]
            spec = row["spec"]
            trace = spec["trace"]
            data = spec["data"]
            check(
                len(bytes.fromhex(row["ckpt"])) == 32
                and 0 < row["changed"] <= 102500
                and spec["mode"] == k
                and spec["seed"] == seed
                and spec["parent"] == parent
                and spec["parameters"] == 102500
                and spec["updates"] == STEPS
                and spec["lr"] == training.RATE
                and spec["batch"] == training.BATCH
                and spec["sources"] == sources
                and spec["signed"] == (k == "signed")
                and spec["slots"] == training.SLOTS
                and spec["graph"]
                and spec["device"] == "cuda",
                "Training record",
            )
            check(
                [r[0] for r in trace] == [1, 6, 7, 16, *range(512, STEPS + 1, 512)]
                and all(
                    len(r[1]) == 7 and np.isfinite(r[1]).all() and min(r[1]) >= 0 for r in trace
                ),
                "Optimizer trace",
            )
            if matched is None:
                matched = data["original"]
            count = 33218 if k == "repeat" else cache.SIZE * cache.GROUPS
            check(
                data["original"] == matched
                and data["uniform"] == uniform
                and data["slots"] == training.SLOTS
                and data["pool"] == count
                and data["rows"] == digest_array((draw * count).astype(np.int64))
                and data["collection"] == (None if k == "repeat" else digest(cache.LOG)),
                "Unmatched inputs",
            )
    return {p: q["ckpt"] for p, q in doc.items()}


@torch.inference_mode()
def diagnose(write):
    from .silhouette_pilot import inputs
    from .silhouette_probe import compare

    weights = files()
    evidence = read(cache.HOME / "contact.json")
    rows = {}
    for s in FITS:
        for k in METHODS:
            policy = make(k, s, 5, weights)
            lens = policy.policy.policy.lens
            for name in ("standard", "short", "corner"):
                entries, rgb = inputs(name)
                stats = compare(lens, entries, rgb)
                group = f"{name}_{k}_{s}"
                rows[group] = {z: np.round(x.astype(float), 6).tolist() for z, x in stats.items()}
                if k in ("v2", "reader"):
                    baseline = "continued" if k == "v2" else "aligned"
                    check(
                        rows[group] == evidence["records"][f"{name}_{baseline}_{s}"],
                        "Original diagnostic changed",
                    )
    emit(DIRECT, dict(fits=digest(MANIFEST), pilot=evidence["pilot"], groups=rows), write)


def report():
    d = read(DIRECT)
    check(d["fits"] == digest(MANIFEST) and len(d["groups"]) == 45, "Diagnostic coverage")
    for name in ("standard", "short", "corner"):
        for k in METHODS:
            rows = [d["groups"][f"{name}_{k}_{s}"] for s in FITS]
            stats = {z: np.array([r[z] for r in rows]) for z in rows[0]}
            check(
                all(a.shape == (3, 32) and np.isfinite(a).all() for a in stats.values()),
                "Pilot coverage",
            )
            check(
                np.array_equal(stats["endpoint"], (stats["position"] < 20) & (stats["angle"] < 20)),
                "Diagnostic",
            )
            print(
                name,
                k,
                *[
                    round(float(stats[z].mean()), 2)
                    for z in ("pose_error", "angle", "pusher", "block")
                ],
                int(stats["endpoint"].sum()),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record", "verify", "weights", "diagnose", "check", "report"))
    a = p.parse_args()
    setup()
    if a.mode in ("record", "weights"):
        record(a.mode == "record")
    print("checked", len(files()), "weight identities")
    if a.mode in ("diagnose", "check"):
        diagnose(a.mode == "diagnose")
    if a.mode in ("diagnose", "check", "report"):
        report()
