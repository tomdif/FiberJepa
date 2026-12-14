"""Strict recovery mode for full joint training on one device.

Use the same arguments as integrate. Require a sidecar on resume so that
a change of runtime is visible, and save interruption and final hashes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import audit, integrate
from .download import digest
from .robot_data import ensure

CUBLAS = ":4096:8"


def environment(device):
    use_cuda = device.type == "cuda"
    if use_cuda:
        ensure(
            os.environ.get("CUBLAS_WORKSPACE_CONFIG") == CUBLAS,
            "Launch with CUBLAS_WORKSPACE_CONFIG=:4096:8",
        )
    return dict(
        mode="strict",
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda) if use_cuda else None,
        cudnn=torch.backends.cudnn.version() if use_cuda else None,
        device=torch.cuda.get_device_name(device) if use_cuda else device.type,
        deterministic=True,
        attention="math",
        cublas=CUBLAS if use_cuda else None,
        wrapper=digest(Path(__file__)),
        trainer=digest(Path(integrate.__file__)),
    )


def recover(a, info):
    state = a.work / (a.name + ".pt")
    stamp = a.work / (a.name + ".strict.json")
    if not a.resume:
        ensure(not state.exists(), "State exists. Use --resume")
        if stamp.exists():
            ensure(
                audit.record(stamp) == dict(runtime=info, events=[]), "Unexpected runtime receipt"
            )
        return []
    ensure(stamp.exists() and state.exists(), "Resume needs matching state and runtime receipt")
    saved = audit.record(stamp)
    ensure(saved["runtime"] == info, "Resume environment changed")
    actual = digest(state)
    if actual == saved.get("snapshot"):
        return saved["events"]
    # An unexpected interruption may occur after another atomic checkpoint
    # and before a planned-stop receipt. The trainer checks code and inputs.
    snapshot = torch.load(state, map_location="cpu", weights_only=True)
    ensure(
        snapshot["steps"] > saved.get("step", 0) and snapshot["config"]["parent"] == a.sha256,
        "Unexpected restart state",
    )
    return [*saved["events"], dict(step=snapshot["steps"], snapshot=actual, planned=False)]


def stamp(file, record):
    file.parent.mkdir(exist_ok=True, parents=True)
    stage = file.with_suffix(".partial")
    stage.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    os.replace(stage, file)


def run(a):
    ensure(a.name and a.name.replace("_", "").isalnum(), "Invalid experiment name")
    device = torch.device(a.device)
    info = environment(device)
    events = recover(a, info)
    file = a.work / (a.name + ".strict.json")
    target = a.output / (a.name + ".pt")
    release = a.logs.parent / "recovery" / (a.name + ".json")
    ensure(not target.exists() and not release.exists(), "Already complete")
    if not a.resume:
        stamp(file, dict(runtime=info, events=[]))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    with sdpa_kernel(SDPBackend.MATH):
        integrate.fit(a)
    if a.stop is not None and a.stop < a.steps:
        sha = digest(a.work / (a.name + ".pt"))
        events.append(dict(step=a.stop, snapshot=sha, planned=True))
        stamp(file, dict(runtime=info, events=events, step=a.stop, snapshot=sha))
        print("Stopped", a.stop, sha, flush=True)
    else:
        stamp(
            release,
            dict(
                runtime=info,
                events=events,
                checkpoint=digest(target),
                log=digest(a.logs / (a.name + ".json")),
            ),
        )


if __name__ == "__main__":
    run(integrate.parser().parse_args())
