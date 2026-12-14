"""Time the complete shared system and a reusable motor context in FP32.

Only device-resident tensors are used. The sensor feature encoding is
included unless the operation is explicitly labelled head_only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import instruments, motor, motor_stream, trajectory

from . import latency as bench
from . import tables
from .download import digest
from .robot_data import ensure

OUTPUT = bench.FOLDER / "motor"
NAMES = (
    "one",
    "one_rgb",
    "independent25",
    "reuse8",
    "reuse64",
    "reencode64",
    "reuse512",
    "head_only",
    "stream",
)
COUNT = 5244250
HEAD = 245536


def scripts():
    files = [
        __file__,
        bench.__file__,
        motor.__file__,
        motor_stream.__file__,
        instruments.__file__,
        instruments.kinematics.__file__,
    ]
    return {Path(f).name: digest(Path(f)) for f in files}


def inputs(system):
    device = next(system.parameters()).device
    rng = np.random.default_rng(617493)
    start = bench.levels(rng, (25, 12))
    cal = system.calibration["cube"]
    x = cal.native("state", start.to(device))
    force = (bench.levels(rng, (25, 1)) + 0.5).abs()
    prev = bench.levels(rng, (25, 2, 5))
    actions = bench.levels(rng, (512, 8, 5))
    image = torch.from_numpy(rng.integers(0, 256, (1, 64, 64, 3), dtype=np.uint8))
    bank = dict(state=start, touch=force, previous=prev, plans=actions, camera=image)
    ids = {k: bench.sha(v) for k, v in bank.items()}
    touch, history, plans, rgb = [v.to(device) for v in (force, prev, actions, image)]
    net = system.motor

    def encode():
        return system.encode("cube", x[:1], history[:1], touch=touch[:1])

    def reuse(n):
        view = encode()
        expanded = motor.Observation(*(t.expand(n, *t.shape[1:]) for t in view))
        change, z = net(expanded, plans[:n])
        return cal.native("state", view.state[:, None, :12] + change[:, :, :12]), z

    def independent(n, rgb_input=None):
        out = system("cube", x[:n], history[:n], plans[:n], touch=touch[:n], frame=rgb_input)
        return out.state, out.embedding

    def repeated():
        def rep(u):
            return u[:1].expand(64, *u.shape[1:])

        out = system("cube", rep(x), rep(history), plans[:64], touch=rep(touch))
        return out.state, out.embedding

    fixed = encode()
    padded = motor.strip(plans[:1])

    def stream():
        cursor = motor_stream.begin(net, fixed)
        steps = []
        for action in padded.unbind(1):
            y, cursor = motor_stream.advance(net, cursor, action)
            steps.append(y)
        return torch.stack(steps, 1).cumsum(1)

    cases = dict(
        one=lambda: independent(1),
        one_rgb=lambda: independent(1, rgb),
        independent25=lambda: independent(25),
        reuse8=lambda: reuse(8),
        reuse64=lambda: reuse(64),
        reencode64=repeated,
        reuse512=lambda: reuse(512),
        head_only=lambda: net(fixed, plans[:1]),
        stream=stream,
    )
    gap = bench.equivalent(stream(), net(fixed, plans[:1]).change)
    ensure(tuple(cases) == NAMES, "Changed workloads")
    return cases, ids, gap


def validate(d, host):
    ensure(d["host"] == host and bench.HARDWARE[host] in d["hardware"], "Hardware")
    ensure(d["script"] == scripts() and d["sha256"] == trajectory.SHA256, "Revision")
    ensure(
        d["parameters"] == COUNT
        and d["head"] == HEAD
        and d["precision"] == "FP32"
        and d["trials"] == bench.TRIALS
        and d["warm"] == bench.WARMUP
        and d["threads"] == 1,
        "Timing configuration",
    )
    ensure(
        tuple(d["results"]) == NAMES
        and 0 <= d["reuse_error"] <= bench.TOL
        and 0 <= d["step_error"] <= bench.TOL,
        "Parity",
    )
    for v in d["results"].values():
        ensure(
            len(v["ns"]) == d["trials"]
            and all(type(x) is int and x > 0 for x in v["ns"])
            and 0 <= v["max_error"] <= bench.TOL
            and len(v["sha256"]) == 64,
            "Samples",
        )
        expected = bench.moments(v["ns"])
        for k, a in expected.items():
            ensure(abs(a - v["ms"][k]) < 1e-7, "Changed latency")
        ensure(v["added_bytes"] is None if host == "apple" else v["added_bytes"] > 0, "Memory")


@torch.inference_mode()
def measure(host, root):
    path = root / (host + ".json")
    ensure(not path.exists(), "Output exists")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cpu" if host == "apple" else "cuda")
    label = bench.hardware(device)
    ensure(bench.HARDWARE[host] in label, "Device")
    model = instruments.load_system(trajectory.DEFAULT, sha256=trajectory.SHA256, device=device)
    cases, bank, gap = inputs(model)
    doc = dict(
        host=host,
        hardware=label,
        device=device.type,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        script=scripts(),
        sha256=trajectory.SHA256,
        parameters=sum(v.numel() for v in model.parameters()),
        head=sum(v.numel() for v in model.motor.parameters()),
        precision="FP32",
        trials=bench.TRIALS,
        warm=bench.WARMUP,
        inputs=bank,
        step_error=gap,
        **bench.calls(cases, device),
    )
    validate(doc, host)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")
    print(host, {k: round(v["ms"]["median"], 3) for k, v in doc["results"].items()})


def report(write=False):
    rows = []
    fixed = None
    for host in bench.HARDWARE:
        d = json.loads((OUTPUT / (host + ".json")).read_text())
        validate(d, host)
        ensure(fixed is None or fixed == d["inputs"], "Unpaired workloads")
        fixed = d["inputs"]
        for k, r in d["results"].items():
            rows.append(
                dict(
                    host=host,
                    work=k,
                    parameters=COUNT,
                    head=HEAD,
                    trials=d["trials"],
                    **{l + "_ms": round(v, 7) for l, v in r["ms"].items()},
                    added_bytes=r["added_bytes"],
                )
            )
    tables.setfile(OUTPUT / "timing.csv", tables.csv_text(rows), write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--host", choices=bench.HARDWARE)
    q.add_argument("--root", type=Path, default=OUTPUT)
    q.add_argument("--write", action="store_true")
    a = q.parse_args()
    if a.host:
        measure(a.host, a.root)
    else:
        report(a.write)
