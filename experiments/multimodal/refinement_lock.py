"""Bind matched readout fits to their parent networks and training-only manifests."""

import argparse

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import audit, evidence, freeze, refine, streams, train
from .download import digest
from .robot_data import ensure

PARENTS = {10: "joint_small", 11: "unified_s0"}


def verify(n, mode, parent, *, name=None):
    if name is None:
        name = f"precision{n}_{mode}"
    file = audit.ROOT / "refinement" / (name + ".json")
    log = audit.record(file)
    bundle = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=log["checkpoint"])
    ref = log["refinement"]
    ensure(
        bundle.info["refinement"] == ref and ref["parent"] == parent.info["sha256"],
        "Different parent",
    )
    ensure(
        bundle.info["count"] == log["count"] == parent.info["count"] + 105552
        and ref["parameters"] == 105552,
        "Size",
    )
    ensure(parent.calibration == bundle.calibration, "Changed calibration")
    actual = bundle.model.state_dict()
    original = parent.model.state_dict()
    ensure(all(torch.equal(t, actual[k]) for k, t in original.items()), "Backbone changed")
    ensure(
        all(k.startswith("refiner.") for k in actual.keys() - original.keys()),
        "Unexpected parameters",
    )
    ensure(parent.info["training"] == bundle.info["training"], "Exposure changed")
    ensure(
        {**parent.info["config"], "refinement": mode} == bundle.info["config"],
        "Changed configuration",
    )
    for k, expected in dict(
        seed=39, samples=32768, steps=12288, batch=256, chunk=256, lr=0.001, mode=mode
    ).items():
        ensure(ref[k] == expected, "Training setting " + k)
    keys = list(streams.ROBOT) + (["wisdm"] if n == 11 else [])
    ensure(keys == list(ref["sources"]), "Unexpected numeric streams")
    for k in keys:
        s = ref["sources"][k]
        fields = 3 if "touch" not in bundle.calibration[k].stats else 6
        ensure(
            s["training"] == audit.pack_hash(k, "train")
            and s["measurements"] == 32768
            and s["predictions"] == 32768 * fields,
            "Unexpected sample",
        )
        scale = np.array(s["scale"])
        ensure(
            scale.shape == (fields, 16) and (scale >= 0.019999).all() and (scale <= 2).all(),
            "Unknown scale",
        )
    trace = log["trace"]
    ensure(len(trace) == ref["steps"], "Truncated readout training")
    rng = np.random.default_rng([4205, ref["seed"]])
    for i, record in enumerate(trace):
        if i % len(keys) == 0:
            order = rng.permutation(keys)
        ensure(
            record["source"] == order[i % len(keys)] and record["step"] == i + 1, "Schedule changed"
        )
        ensure(
            abs(record["lr"] - train.schedule(i, len(trace), ref["lr"])) < 1e-12, "Learning rate"
        )
    loss, grad = np.array([(r["loss"], r["gradient"]) for r in trace]).T
    ensure(np.isfinite(loss + grad).all() and (grad >= 0).all(), "Numerical failure")
    return dict(
        model=bundle.info["sha256"],
        log=digest(file),
        config=ref,
        first=float(loss[:512].mean()),
        last=float(loss[-512:].mean()),
        clipped=int((grad > 1).sum()),
        grad_max=float(grad.max()),
    )


def run(write=False):
    audit.start()
    result = {}
    code = None
    for n, name in PARENTS.items():
        parent = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=freeze.lookup(name)["model"])
        rows = [verify(n, m, parent) for m in refine.MODES]
        a, b = [r["config"] for r in rows]
        ensure({**a, "mode": "latent"} == b, "Mismatch between paired columns")
        if code is not None:
            ensure(code == a["code"], "Training source changed")
        code = a["code"]
        result.update({f"precision{n}_{m}": r for m, r in zip(refine.MODES, rows, strict=True)})
    evidence.publish("frozen/refinement", result, write)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    for name, data in run(parser.parse_args().write).items():
        print(name, data["model"])
