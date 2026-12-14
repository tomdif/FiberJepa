"""Register tiny consistency probes against one immutable parent before test scoring."""

from __future__ import annotations

import argparse
import math

import numpy as np

from . import agreement_data as data
from . import agreement_fit as fit
from . import audit, tables, train
from .download import digest
from .robot_data import ensure


def read(name, variant, parent):
    file = fit.ROOT / name / "train.json"
    record = audit.record(file)
    net, spec = fit.restore(name, parent, record["sha256"])
    ensure(spec == record["spec"] and variant == spec["variant"], "Different training assignment")
    sources = [s for s in data.DOMAINS if variant != "transfer" or s not in data.SKIP]
    ensure(list(spec["training"]) == sources, "Source list")
    ensure(spec["files"] == {k: audit.pack_hash(k, "train") for k in sources}, "Wrong partition")
    ensure(
        spec["steps"] == fit.STEPS
        and spec["seed"] == data.SEED
        and spec["rate"] == fit.LR
        and spec["batch"] == fit.BATCH,
        "Changed training budget",
    )
    ensure(record["count"] == sum(p.numel() for p in net.parameters()), "Wrong size")
    trace = np.asarray(record["trace"])
    ensure(trace.shape == (fit.STEPS, 4) and np.isfinite(trace).all(), "Invalid training trace")
    for i, (loss, norm, lr, rate) in enumerate(trace):
        ensure(
            loss >= 0
            and norm >= 0
            and 0 <= rate <= 1
            and math.isclose(lr, train.schedule(i, fit.STEPS, fit.LR)),
            "Invalid update",
        )
    return dict(
        sha256=record["sha256"],
        log=digest(file),
        parameters=record["count"],
        clipped=int((trace[:, 1] > 1).sum()),
        max_norm=float(trace[:, 1].max()),
        loss_first180=float(trace[:180, 0].mean()),
        loss_last180=float(trace[-180:, 0].mean()),
        **spec,
    )


def run(prefix=fit.PREFIX, parent=fit.PARENT, write=False):
    dest = audit.PAPER / "frozen" / (prefix + ".json")
    results = {prefix + "_" + k: read(prefix + "_" + k, k, parent) for k in fit.VARIANTS}
    base = results[prefix + "_predictive"]
    for k, r in results.items():
        ensure(
            r["code"] == base["code"] and r["parameters"] == base["parameters"], "Different design"
        )
        ensure(all(m == base["training"][n] for n, m in r["training"].items()), "Mismatched pairs")
        print(
            k,
            r["parameters"],
            round(r["loss_first180"], 4),
            round(r["loss_last180"], 4),
            flush=True,
        )
    ensure(not write or not dest.exists(), "Already frozen")
    tables.setfile(dest, results, write)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--prefix", default=fit.PREFIX)
    p.add_argument("--parent", default=fit.PARENT)
    args = p.parse_args()
    run(args.prefix, args.parent, args.write)
