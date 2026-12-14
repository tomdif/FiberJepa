"""Register all sensor checks, the frozen encoder and the new evaluation pools."""

import argparse

import numpy as np

from fiberjepa import relations

from . import agreement_data as data
from . import agreement_fit as first
from . import audit, droid_more, tables, train
from . import relation_fit as fit
from .download import digest
from .robot_data import ensure


def reference():
    return audit.record(audit.PAPER / "frozen" / (first.PREFIX + ".json"))


def read(name, mode, parent, previous):
    file = fit.ROOT / name / "train.json"
    record = audit.record(file)
    net, spec = fit.restore(name, parent, record["sha256"])
    ensure(spec == record["spec"] and mode == spec["mode"], "Readout mismatch")
    old = previous[first.PREFIX + ("_transfer" if mode == "transfer" else "_predictive")]
    for k in ("parent", "weight", "seed", "batch", "training", "files"):
        ensure(spec[k] == old[k], "Changed fit inputs " + k)
    ensure(list(spec["training"]) == list(old["training"]), "Source order changed")
    ensure(
        spec["files"] == {s: audit.pack_hash(s, "train") for s in spec["training"]}, "Data mismatch"
    )
    ensure(
        spec["steps"] == fit.STEPS
        and spec["seed"] == data.SEED
        and spec["rate"] == fit.RATE
        and spec["batch"] == first.BATCH
        and spec["edge"] == fit.EDGE_WEIGHT
        and spec["code"] == fit.code(),
        "Training implementation changed",
    )
    ensure(record["count"] == sum(p.numel() for p in net.parameters()), "Wrong size")
    log = np.asarray(record["trace"])
    ensure(log.shape == (fit.STEPS, 5) and np.isfinite(log).all() and (log >= 0).all(), "Bad trace")
    ensure(
        np.allclose(log[:, 0], log[:, 1] + fit.EDGE_WEIGHT * log[:, 2], atol=2e-7, rtol=2e-7),
        "Loss mixture",
    )
    ensure(
        np.allclose(
            log[:, 4],
            [train.schedule(i, fit.STEPS, fit.RATE) for i in range(fit.STEPS)],
            rtol=1e-10,
            atol=1e-14,
        ),
        "Rate changed",
    )
    return dict(
        sha256=record["sha256"],
        log=digest(file),
        parameters=record["count"],
        clipped=int((log[:, 3] > 1).sum()),
        max_norm=float(log[:, 3].max()),
        loss_first180=float(log[:180, 0].mean()),
        loss_last180=float(log[-180:, 0].mean()),
        new_index=digest(droid_more.INDEX),
        **spec,
    )


def run(prefix=fit.PREFIX, parent=first.PARENT, write=False):
    dest = audit.PAPER / "frozen" / (prefix + ".json")
    droid_more.check(audit.record(droid_more.INDEX))
    old = reference()
    result = {prefix + "_" + k: read(prefix + "_" + k, k, parent, old) for k in relations.MODES}
    ensure(len({d["parameters"] for d in result.values()}) == 1, "Inconsistent size")
    for k, r in result.items():
        print(k, r["parameters"], round(r["loss_first180"], 4), round(r["loss_last180"], 4))
    ensure(not write or not dest.exists(), "Already registered")
    tables.setfile(dest, result, write)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(write=p.parse_args().write)
