"""Compare the serial, two-worker and interrupted CPU demonstrations, one tensor at a time."""

from __future__ import annotations

import argparse
from collections import Counter

import torch

from fiber.multimodal import load_checkpoint

from . import audit, distributed, tables
from .download import digest
from .robot_data import ensure

POLICY = {"serial75": [1] * 24, "gloo75": [2] * 24, "restart75": [2] * 12 + [1] * 12}
OUTPUT = audit.PAPER / "parallel.json"


def compare(trace, reference, ranks):
    ensure([r["workers"] for r in trace] == ranks, "Wrong worker counts")
    for actual, expected in zip(trace, reference, strict=True):
        ensure({**actual, "workers": 1} == expected, "Different optimizer trace")


def check():
    audit.start()
    base = None
    first = None
    result = {}
    names = "speech shear wisdm soundact cria".split()
    for name, workers in POLICY.items():
        summary = audit.trace(name)
        path = audit.ROOT / "train" / (name + ".json")
        log = audit.record(path)
        model = load_checkpoint(audit.MODELS / (name + ".pt"), sha256=summary["sha256"]).model
        spec, trace = log["training"], log["trace"]
        if base is None:
            first = model.state_dict()
            base = log
            ensure(
                spec["device"] == "cpu"
                and spec["precision"] == "fp32"
                and spec["size"] == "micro"
                and spec["bs"] == 16
                and spec["distributed"]["batches_per_step"] == 2
                and list(spec["training"]) == names
                and spec["reciprocal"]
                and spec["probe"] == 4
                and spec["seed"] == 0
                and spec["steps"] == 24
                and spec["mapped"]
                and all(spec["config"][k] for k in ("motion", "response", "temporal", "stereo")),
                "Wrong demonstration",
            )
        ensure(spec == base["training"], "Different experiment")
        compare(trace, base["trace"], workers)
        other = model.state_dict()
        ensure(first.keys() == other.keys(), "Different architecture")
        for k, v in first.items():
            torch.testing.assert_close(other[k], v, rtol=0, atol=0, msg=k)
        result[name] = dict(
            weights=summary["sha256"],
            log=digest(path),
            tensors=distributed.fingerprint(model),
            steps_by_worker_count={str(n): i for n, i in sorted(Counter(workers).items())},
        )
    ensure(len({d["tensors"] for d in result.values()}) == 1, "Tensor digest mismatch")
    pairs = Counter(" + ".join(sorted(b["source"] for b in r["batches"])) for r in trace)
    return dict(
        runtime=spec["torch"],
        parameters=log["count"],
        tensors=len(first),
        steps=spec["steps"],
        rows_per_step=spec["distributed"]["effective_batch"],
        batches=spec["distributed"]["batches_per_step"] * spec["steps"],
        examples_per_batch=spec["bs"],
        sources=spec["training"],
        mixed_steps=sum(r["batches"][0]["source"] != r["batches"][1]["source"] for r in trace),
        combinations=dict(sorted(pairs.items())),
        clipped_steps=summary["clipped"],
        gradient_max=summary["norm_max"],
        loss=summary["loss"],
        runs=result,
    )


def verify(files):
    row = audit.record(OUTPUT)
    ensure(row["runs"].keys() == POLICY.keys(), "Parallel fit set")
    for name, values in row["runs"].items():
        ensure(
            values["weights"] == files[f"models/multimodal/{name}.pt"]
            and values["log"] == files[f"results/multimodal/train/{name}.json"],
            "Parallel files",
        )
    ensure(len({d["tensors"] for d in row["runs"].values()}) == 1, "Parallel digests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    data = check()
    tables.setfile(OUTPUT, data, p.parse_args().write)
    print(
        "Verified serial, two-worker and restarted weights and traces.",
        data["parameters"],
        "parameters.",
    )
