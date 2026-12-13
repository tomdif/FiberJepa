"""Count the E5 four-task footprint after deduplicating identical parameter sets."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from .transcript import DOCS, FITS, TASKS, check, emit, read

PATH = DOCS / "peer-size.json"
PARTS = ("encoder", "projector", "predictor", "pred_proj", "action_encoder", "inverse_actor")


def parts(state):
    # For this architecture the only state other than parameters is in
    # BatchNorm running statistics. Cross-check against model.parameters().
    check({key.split(".")[0] for key in state} == set(PARTS), "Submodules")
    sizes = {}
    for module in PARTS:
        digest = hashlib.sha256()
        n = 0
        for k in sorted(state):
            if not k.startswith(module + ".") or k.split(".")[-1] in (
                "running_mean",
                "running_var",
                "num_batches_tracked",
            ):
                continue
            x = state[k]
            check(x.dtype == torch.float32, "Parameter type")
            digest.update(k.encode())
            digest.update(str(tuple(x.shape)).encode())
            digest.update(x.contiguous().numpy().tobytes())
            n += x.numel()
        check(n > 0, "Empty component")
        sizes[module] = dict(count=n, sha256=digest.hexdigest())
    return sizes


def collect(root, methods):
    out = {}
    for s in FITS:
        result = {}
        for task in TASKS:
            path = root / "checkpoints" / f"recovery_delta_full_{task}_s{s}" / "weights_epoch_5.pt"
            check(
                hashlib.sha256(path.read_bytes()).hexdigest() == methods[task][str(s)]["ckpt"],
                "Checkpoint",
            )
            state = torch.load(path, map_location="cpu", weights_only=True)
            result[task] = parts(state)
        out[str(s)] = result
    return out


def parse(all_fits, methods):
    output = {}
    check(set(all_fits) == {str(s) for s in FITS}, "Seeds")
    for s in all_fits:
        data = all_fits[s]
        sizes = {}
        for task in TASKS:
            m = methods[task][s]
            check(set(data[task]) == set(PARTS), "Component names")
            sizes[task] = sum(v["count"] for v in data[task].values())
            check(
                sizes[task] == m["parameters"] and data[task]["encoder"]["count"] == m["encoder"],
                "Model size mismatch",
            )
        copies = {k: {v[k]["sha256"]: v[k]["count"] for v in data.values()} for k in PARTS}
        shared = [k for k in PARTS if len(copies[k]) == 1]
        check(
            shared == ["encoder", "projector"]
            and all(len(copies[k]) == 4 for k in PARTS if k not in shared),
            "Unexpected sharing",
        )
        footprint = sum(sum(a.values()) for a in copies.values())
        output[s] = dict(active=sizes, distinct=footprint, shared=shared)
    return output


def main(root, write):
    check(not write or root, "Use original checkpoints")
    methods = read(DOCS / "peer.json")["policies"]
    data = collect(root, methods) if root else read(PATH)["components"]
    summary = parse(data, methods)
    emit(PATH, dict(summary=summary, components=data), write)
    print("E5 parameters", summary["0"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--write", action="store_true")
    main(**vars(cli.parse_args()))
