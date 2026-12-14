"""Compare all joint objectives after reopening the same optimizer state."""

import argparse
from pathlib import Path

import torch

from fiber.multimodal import load_checkpoint

from . import audit, continual_lock, distributed, integration_lock, reproducible, tables
from .download import digest
from .robot_data import ensure

STEPS = 208
MID = 104
FULL = "resume13_full"
SPLIT = "resume13_split"
PARENT = "shared12_s0"
ROOT = audit.ROOT / "recovery"
DEST = audit.PAPER / "recovery.json"


def check():
    audit.start()
    receipt = continual_lock.verify(PARENT, 0, "projected")
    parent = load_checkpoint(audit.MODELS / (PARENT + ".pt"), sha256=receipt["model"])
    summary = {}
    files = {}
    shared = {}
    for name in (FULL, SPLIT):
        path = ROOT / (name + ".json")
        record = audit.record(path)
        config = record["runtime"]
        ensure(
            config["deterministic"]
            and config["attention"] == "math"
            and config["cudnn"] is not None
            and config["cublas"] == reproducible.CUBLAS
            and config["wrapper"] == digest(Path(reproducible.__file__))
            and config["trainer"] == digest(Path(reproducible.integrate.__file__)),
            "Runtime changed",
        )
        log = audit.ROOT / "integration" / (name + ".json")
        trace = audit.record(log)
        entry = integration_lock.verify(
            name,
            parent,
            "spoken_future",
            steps=STEPS,
            lr=0.00015,
            goals="slots",
            paths="area",
            temporal=True,
            implementation=integration_lock.SECOND,
        )
        ensure(
            config["device"] == entry["config"]["device"]
            and config["torch"] == entry["config"]["torch"]
            and entry["log"] == record["log"]
            and entry["model"] == record["checkpoint"]
            and entry["parameters"] == 4772904,
            "Inconsistent receipt",
        )
        ensure(len(record["events"]) == int(name == SPLIT), "Unrecorded stop")
        for event in record["events"]:
            ensure(
                event["planned"]
                and event["step"] == MID
                and len(bytes.fromhex(event["snapshot"])) == 32,
                "Restart marker",
            )
        weights = audit.MODELS / (name + ".pt")
        bundle = load_checkpoint(weights, sha256=entry["model"])
        for p in (path, log, weights):
            files[p.as_posix()] = digest(p)
        shared[name] = (bundle.model.state_dict(), trace, config)
        summary[name] = dict(
            digest=distributed.fingerprint(bundle.model), events=record["events"], **entry
        )
    first, original, old = shared[FULL]
    second, resumed, new = shared[SPLIT]
    ensure(
        first.keys() == second.keys() and old == new and original["config"] == resumed["config"],
        "Unmatched executions",
    )
    delta = torch.cat([(first[k] - second[k]).flatten().double() for k in first])
    same = sum(r == s for r, s in zip(original["trace"], resumed["trace"], strict=True))
    return dict(
        runtime=old,
        parent=receipt["model"],
        steps=STEPS,
        stop=MID,
        tensors=len(first),
        parameters=original["count"],
        unchanged=int((delta == 0).sum()),
        max_abs=float(delta.abs().max()),
        identical_updates=same,
        logs=summary,
        files=files,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    row = check()
    tables.setfile(DEST, row, p.parse_args().write)
    print({k: row[k] for k in ("parameters", "unchanged", "max_abs", "identical_updates")})
