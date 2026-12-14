"""Bind all stage weights, traces, code and selected weights before outcome analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint
from fiberjepa import kinematics, motor

from . import motor_balance as mix
from . import motor_data as bank
from . import motor_fit as fit
from . import train
from .download import digest
from .robot_data import ensure

SEEDS = (0, 42, 3072)
PRIMARY = "response_joint_s0"
NAMES = {
    f"response_{mode}_s{seed}": (mode, seed)
    for seed in SEEDS
    for mode in (motor.MODES if seed == 0 else ("joint", "physical", "numeric"))
}
PAPER = Path("benchmarks/multimodal")
LOCK = PAPER / "frozen/motor.json"
SYSTEM = fit.OUT / "fiber13_motor_s0.pt"


def load(name, sha, device="cpu"):
    file = fit.OUT / (name + ".pt")
    ensure(digest(file) == sha, "Weight changed")
    d = torch.load(file, map_location="cpu", weights_only=True)
    config = d["config"]
    mode, seed = NAMES[name]
    ensure(
        config["mode"] == mode
        and config["seed"] == seed
        and config["parent"] == bank.PARENT
        and config["steps"] == 24576
        and config["group"] == 96
        and config["lr"] == 0.002,
        "Recipe",
    )
    ensure(
        config["code"] == mix.code()
        and config["inputs"] == {k: bank.spec(k, "train")["inputs"] for k in bank.SOURCES},
        "Training code or source",
    )
    with torch.random.fork_rng(devices=[]):
        model = motor.Motor(mode)
    model.load_state_dict(d["weights"], strict=True)
    ensure(
        sum(p.numel() for p in model.parameters()) == config["count"] == 245536
        and all(torch.isfinite(p).all() for p in model.parameters()),
        "Weights",
    )
    return model.eval().to(device), config


def inspect(name):
    file = fit.LOG / (name + ".json")
    log = json.loads(file.read_text())
    net, config = load(name, log["sha256"])
    ensure(config == log["config"], "Metadata")
    columns = [f"{k}_{item}" for k in bank.SOURCES for item in ("physical", "latent")] + ["preclip"]
    trace = np.array(log["trace"], dtype=np.float64)
    ensure(
        log["columns"] == columns
        and trace.shape == (config["steps"], len(columns))
        and np.isfinite(trace).all()
        and (trace[:, ::2] >= 0).all(),
        "Trace",
    )
    return net, dict(
        sha256=log["sha256"],
        log=digest(file),
        config=config,
        first=trace[:512].mean(0).round(7).tolist(),
        last=trace[-512:].mean(0).round(7).tolist(),
        max_grad=float(trace[:, -1].max()),
        columns=columns,
    )


def packet(net, sha):
    b = load_checkpoint(bank.FILE, sha256=bank.PARENT)
    model = kinematics.PredictiveSystem(b.model, net, b.calibration)
    return dict(
        format=kinematics.FORMAT,
        mode=net.mode,
        parameters=sum(p.numel() for p in model.parameters()),
        parent=bank.PARENT,
        extension=sha,
        config=b.info["config"],
        normalization={k: v.stats for k, v in b.calibration.items()},
        weights=model.state_dict(),
    )


def export(write=False):
    net, proof = inspect(PRIMARY)
    s = packet(net, proof["sha256"])
    ensure(s["parameters"] == 5244250, "Total parameters")
    if write:
        ensure(not SYSTEM.exists(), "Existing system")
        train.store(SYSTEM, s)
    key = digest(SYSTEM)
    whole = kinematics.load_system(SYSTEM, sha256=key)
    expected = torch.load(SYSTEM, map_location="cpu", weights_only=True)
    for weights in (expected.pop("weights"), whole.state_dict()):
        torch.testing.assert_close(weights, s["weights"], atol=0, rtol=0)
    s.pop("weights")
    ensure(s == expected, "Packaged metadata")
    print(SYSTEM, key)
    return key


def verify(write=False):
    ensure(len(NAMES) == 13, "Panel")
    panel = {name: inspect(name)[1] for name in NAMES}
    first = panel[PRIMARY]["config"]
    ensure(
        all(
            all(
                v["config"][k] == first[k]
                for k in ("samples", "inputs", "scale", "code", "torch", "precision")
            )
            for v in panel.values()
        ),
        "Inputs differ",
    )
    ensure(len({v["sha256"] for v in panel.values()}) == len(panel), "Weight reuse")
    data = dict(primary=PRIMARY, system=export(), parent=bank.PARENT, models=panel)
    if write:
        with LOCK.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    ensure(json.loads(LOCK.read_text()) == data, "Different weight registry")
    print("Verified", len(panel), "response models", digest(LOCK))
    return data


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--export", action="store_true")
    q.add_argument("--write", action="store_true")
    args = q.parse_args()
    torch.set_num_threads(1)
    (export if args.export else verify)(args.write)
