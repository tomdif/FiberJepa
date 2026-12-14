"""Verify the generated-only prior, every transferred tensor and all train-only updates."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, replace

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import (
    adapt_fit,
    audit,
    bridge_data,
    consolidation_lock,
    continual_lock,
    freeze,
    prior,
    streams,
    train,
)
from .download import digest
from .robot_data import ensure

CODE = "6427fa82f2d926bbb8080a4c31e8103e324d906103d1a9dc6efc3328070b8965"
PRIOR = "9af8a4af776688895eee623f550cca6655404e4036153863455a436958f05dce"
PARENT = "precision11_latent"
PRIMARY = "adaptive11_s0"
LOCK = freeze.ROOT / "adaptive.json"


def progress(spec, trace, groups=None):
    n = spec["steps"]
    ensure(len(trace) == n, "Incomplete training")
    rng = np.random.default_rng([74625, spec["seed"]])
    for i, row in enumerate(trace):
        step = i + 1
        ensure(
            row["step"] == step and abs(row["lr"] - train.schedule(i, n, spec["lr"])) < 1e-12,
            "Update schedule",
        )
        ensure(
            0 <= row["loss"] < math.inf and 0 <= row["gradient"] < math.inf,
            "Invalid training measurement",
        )
        ensure(
            ("relative_update" in row) == (step % 64 == 0 or step in (1, 16, n))
            and 0 <= row.get("relative_update", 0) < math.inf,
            "Optimizer probe",
        )
        if groups is None:
            ensure(
                all(
                    len(row[k]) == 3 and all(0 <= x < math.inf for x in row[k])
                    for k in ("mse", "repeat")
                ),
                "Scalar measurement",
            )
        else:
            if i % len(groups) == 0:
                order = rng.permutation(groups)
            ensure(row["source"] == order[i % len(groups)], "Wrong source order")
            ensure(
                0 <= row["mix"] <= 1.000001
                and 0 <= row["parent"] < math.inf
                and 0 <= row["scalar"] < math.inf,
                "Gain measurement",
            )
    out = {
        k: continual_lock.summary([r[k] for r in trace if k in r])
        for k in ("loss", "gradient", "relative_update")
    }
    out["clipped"] = sum(r["gradient"] > 1 for r in trace)
    return out


def scalar():
    from . import outside_scalar

    name = prior.NAME
    file = audit.ROOT / "prior" / (name + ".json")
    path = audit.MODELS / (name + ".pt")
    log = audit.record(file)
    m = prior.load(path, outside_scalar.IDENTITY)
    config = log["config"]
    ensure(
        torch.load(path, map_location="cpu", weights_only=True)["config"] == config
        and consolidation_lock.identify(config["sources"]) == PRIOR
        and log["checkpoint"] == outside_scalar.IDENTITY,
        "Scalar provenance",
    )
    ensure(
        sum(p.numel() for p in m.parameters()) == log["count"] == 106369
        and all(torch.isfinite(v).all() for v in m.state_dict().values()),
        "Wrong scalar prior",
    )
    return m, dict(
        model=log["checkpoint"],
        log=digest(file),
        parameters=log["count"],
        config=config,
        trace=progress(config, log["trace"]),
    )


def verify(name, base, m, receipt, *, implementation=CODE):
    file = adapt_fit.ROOT / (name + ".json")
    log = audit.record(file)
    spec = log["config"]
    child = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=log["checkpoint"])
    ensure(
        spec == child.info["adaptive"] and child.calibration == base.calibration,
        "Changed calibration",
    )
    ensure(
        spec["parent"] == base.info["sha256"]
        and spec["statistics"] == receipt["model"]
        and consolidation_lock.identify(spec["code"]) == implementation,
        "Parent or code changed",
    )
    ensure(all(spec[k] == v for k, v in adapt_fit.SETTINGS.items()), "Changed recipe")
    ensure(
        log["count"] == child.info["count"] == base.info["count"] + 120258,
        "Unexpected number of parameters",
    )
    for k, v in base.info.items():
        if k not in ("count", "sha256", "config"):
            ensure(child.info[k] == v, "Modified ancestry")
    ensure(
        child.info["config"] == asdict(replace(base.model.config, refinement="adaptive")),
        "Configuration",
    )
    state = child.model.state_dict()
    earlier = base.model.state_dict()
    ensure(all(torch.equal(state[k], v) for k, v in earlier.items()), "Changed parent weights")
    ensure(
        all(torch.equal(state["refiner.statistics." + k], v) for k, v in m.state_dict().items()),
        "Changed prior",
    )
    ensure(
        all(
            k.startswith(("refiner.blend.", "refiner.statistics."))
            for k in state.keys() - earlier.keys()
        ),
        "Unexpected weights",
    )
    order = [*streams.ROBOT, "wisdm", "synthetic"]
    if base.info.get("integration", {}).get("pairing", "none") != "none":
        order.append("bridge")
    ensure(list(spec["sources"]) == order, "Unexpected training sources")
    for source, entry in spec["sources"].items():
        if source == "synthetic":
            sha = spec["code"]["experiments/multimodal/processes.py"]
        elif source == "bridge":
            sha = digest(bridge_data.INDEX)
        else:
            sha = audit.pack_hash(source, "train")
        ensure(
            entry["training"] == sha
            and entry["rows_used"] == spec["samples"]
            and len(entry["truth"]) == 64,
            "Different supervision",
        )
        fields = (
            6 if source in base.calibration and "touch" in base.calibration[source].stats else 3
        )
        scale = np.asarray(entry["scale"])
        ensure(
            scale.shape == (fields, 16) and (scale >= 0.01999).all() and (scale <= 2).all(),
            "Scale mismatch",
        )
        ensure(
            spec["samples"] * fields <= entry["measured"] <= spec["samples"] * fields * 16,
            "Unknown masks",
        )
    trace = progress(spec, log["trace"], order)
    trace["share"] = {
        k: float(np.mean([r["mix"] for r in log["trace"] if r["source"] == k])) for k in order
    }
    return dict(
        model=log["checkpoint"],
        log=digest(file),
        parameters=log["count"],
        config=spec,
        trace=trace,
        prior=receipt,
    )


def run(write=False):
    audit.start()
    earlier = audit.record(freeze.ROOT / "refinement.json")[PARENT]
    base = load_checkpoint(audit.MODELS / (PARENT + ".pt"), sha256=earlier["model"])
    result = verify(PRIMARY, base, *scalar())
    return consolidation_lock.register({PRIMARY: result}, LOCK, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    for name, record in run(p.parse_args().write).items():
        print(name, record["model"])
