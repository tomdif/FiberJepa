"""Use the same nine inference workloads for the three main continuations and raw joint fit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint

from . import audit, latency_report, tables
from . import latency as bench
from .download import digest
from .robot_data import ensure

SIZES = {"shared12_s0": 4436016, "integrated_s0": 4772904, "fiber13_s0": 4998714}
OUTPUT = bench.FOLDER / "continuations"


def spec(model):
    return dict(model=tables.identity(model), parameters=SIZES[model])


def scripts():
    return dict(code=digest(Path(bench.__file__)), driver=digest(Path(__file__)))


def validate(doc, host, model):
    ensure(all(doc[k] == v for k, v in scripts().items()), "Timing program changed")
    latency_report.check(doc, host, model, spec(model))


@torch.inference_mode()
def measure(host, model, root):
    file = root / host / (model + ".json")
    ensure(not file.exists(), "Output exists")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cpu" if host == "apple" else "cuda")
    name = bench.hardware(device)
    ensure(bench.HARDWARE[host] in name, "Unexpected hardware")
    bundle = load_checkpoint(
        bench.ROOT / (model + ".pt"), device=device, sha256=spec(model)["model"]
    )
    net = bundle.model
    cases, data = bench.inputs(net)
    report = dict(
        host=host,
        hardware=name,
        device=device.type,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        model=model,
        sha256=bundle.info["sha256"],
        parameters=bundle.info["count"],
        parameter_bytes=sum(p.numel() * p.element_size() for p in net.parameters()),
        buffers=sum(p.numel() * p.element_size() for p in net.buffers()),
        smoke=False,
        precision="FP32",
        trials=bench.TRIALS,
        warm=bench.WARMUP,
        chunk=bench.CHUNK,
        inputs=data,
        **scripts(),
        **bench.calls(cases, device),
    )
    validate(report, host, model)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x") as stream:
        stream.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(
        host,
        model,
        {k: round(z["ms"]["median"], 3) for k, z in report["results"].items()},
        flush=True,
    )


def summary(write=False):
    reference = audit.record(bench.FOLDER / "apple/unified_s0.json")["inputs"]
    rows = []
    for host in bench.HARDWARE:
        for model in SIZES:
            file = OUTPUT / host / (model + ".json")
            doc = audit.record(file)
            validate(doc, host, model)
            ensure(doc["inputs"] == reference, "Unmatched data")
            for k, z in doc["results"].items():
                rows.append(
                    dict(
                        host=host,
                        model=model,
                        workload=k,
                        parameters=doc["parameters"],
                        trials=doc["trials"],
                        median_ms=z["ms"]["median"],
                        p95_ms=z["ms"]["p95"],
                        mean_ms=z["ms"]["mean"],
                        extra_bytes=z["added_bytes"] if z["added_bytes"] is not None else "",
                        file=str(file.relative_to(OUTPUT)),
                        digest=digest(file),
                    )
                )
    tables.setfile(OUTPUT / "calls.csv", tables.csv_text(rows), write)
    print("Checked", sum(r["trials"] for r in rows), "calls")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", choices=bench.HARDWARE)
    p.add_argument("--models", choices=SIZES, nargs="+", default=list(SIZES))
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.host:
        ensure(not a.write, "Select measurement or table")
        for n in a.models:
            measure(a.host, n, a.out)
    else:
        summary(a.write)
