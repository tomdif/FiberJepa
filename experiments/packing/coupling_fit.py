"""Teach the motion fractions from before/after optical estimates on eight-cube runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from fiberjepa import coupling

from . import protocol as p
from . import reference

MODEL = Path("models/packing")
LOG = p.ROOT / "coupling"
SETS = {
    "train": ("packing-cameras-8", "cameras/cube8/pictures"),
    "development": ("packing-seams", "seams/clean4"),
}
MODES = ("full", "no_touch", "no_aperture", "position")
SEEDS = (0, 42, 3072)
UPDATES = 1536
BATCH = 96
FIELDS = ("arm", "scan", "reads", "queries", "selected", "estimates")


class Example(NamedTuple):
    source: Tensor
    path: Tensor
    length: Tensor
    target: Tensor


def tracks(file):
    # Never load reference object states, ground truth, task coordinates,
    # controls, success flags or goal images from the episode archive.
    with np.load(file, allow_pickle=False) as data:
        a, scan, reads, queries, selected, poses = (data[k] for k in FIELDS)
    p.check(
        a.shape == (sum(queries), 19) and poses.shape == (sum(reads), 8, 5),
        "Eight-cube inputs only",
    )
    o = offset = 0
    for n, m in zip(reads, queries, strict=True):
        for k in range(o, o + n - 1):
            j = selected[k]
            left, right = poses[k : k + 2, j]
            # Both endpoints must have direct top evidence.
            if min(left[-1], right[-1]) <= 0:
                continue
            arm = a[offset + scan[k] : offset + scan[k + 1] + 1]
            p.check(len(arm) > 1 and scan[k + 1] < m, "Crossed an episode")
            yield left[:4], arm, right[:4]
        offset += m
        o += n


def dataset(split):
    key, root = SETS[split]
    path = reference.DIR.parent / "artifacts" / (key + ".json")
    manifest = json.loads(path.read_text())
    rows = []
    for t in range(1, 6):
        for g in p.GROUPS:
            file = p.ROOT / root / f"{g}_{t}.npz"
            p.check(p.digest(file) == manifest["files"][str(file)]["sha256"], "Changed recording")
            rows.extend(tracks(file))
    x, frames, y = zip(*rows, strict=True)
    length = torch.tensor([len(a) for a in frames])
    arm = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(a, dtype=torch.float32) for a in frames], batch_first=True
    )
    data = Example(
        torch.tensor(np.stack(x), dtype=torch.float32),
        coupling.wrist(arm),
        length,
        torch.tensor(np.stack(y), dtype=torch.float32),
    )
    return data, dict(
        manifest=p.digest(path), rows=len(rows), tensors=p.key(*(x.numpy() for x in data))
    )


def inputs(path, mode):
    if mode == "full":
        return path
    if mode not in MODES:
        raise ValueError("Unknown measurements")
    a = path.clone()
    if mode in ("position", "no_touch"):
        a[..., 6] = 0
    if mode in ("position", "no_aperture"):
        a[..., 5] = 1.5
    return a


def fit(data, mode, seed, steps=UPDATES):
    torch.manual_seed(seed)
    model = coupling.Coupling()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.001)
    x, a, n, y = data
    a = inputs(a, mode)
    target = coupling.embedding(y)
    log = []
    for k in range(steps):
        ix = torch.randint(len(x), (BATCH,))
        optim.param_groups[0]["lr"] = 0.0002 + 0.0038 * (0.5 + 0.5 * math.cos(math.pi * k / steps))
        out = model(x[ix], a[ix], n[ix])
        residual = 1000 * (coupling.embedding(out.pose) - target[ix])
        loss = (residual.square().sum(1) + 2.25).sqrt().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 20, error_if_nonfinite=True)
        optim.step()
        if (k + 1) % 128 == 0 or k + 1 == steps:
            log.append([k + 1, float(loss.detach())])
    return model.eval(), log


@torch.inference_mode()
def diagnostics(model, data, mode):
    x, a, n, y = data
    result = model(x, inputs(a, mode), n)

    def summary(pred):
        error = 1000 * (pred[:, :3] - y[:, :3]).norm(dim=1).numpy()
        angle = (pred[:, 3] - y[:, 3]) * 4
        yaw = torch.atan2(angle.sin(), angle.cos()).abs() * 45 / math.pi
        return dict(
            n=len(error),
            mean_mm=float(error.mean()),
            median_mm=float(np.median(error)),
            p95_mm=float(np.quantile(error, 0.95)),
            max_mm=float(error.max()),
            within10=int((error <= 10).sum()),
            mean_angle_degrees=float(yaw.mean()),
        )

    return dict(learned=summary(result.pose), previous=summary(x))


def name(mode, seed):
    return "coupling_" + mode + "_s" + str(seed)


def run(path, logs, modes, seeds, steps):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, source = dataset("train")
    dev, held = dataset("development")
    print(source, held, flush=True)
    for seed in seeds:
        for mode in modes:
            net, trace = fit(train, mode, seed, steps)
            record = dict(
                format="fiber-coupling-v1",
                source=source,
                seed=seed,
                mode=mode,
                steps=steps,
                batch=BATCH,
                torch_version=str(torch.__version__),
                code=p.digest(__file__),
                module=p.digest(coupling.__file__),
                parameters=sum(q.numel() for q in net.parameters()),
            )
            prefix = name(mode, seed)
            file = path / (prefix + ".pt")
            log = logs / (prefix + ".json")
            file.parent.mkdir(parents=True, exist_ok=True)
            log.parent.mkdir(parents=True, exist_ok=True)
            p.check(not (file.exists() or log.exists()), "Refusing to replace a fit")
            with file.open("xb") as f:
                torch.save(dict(record, weights=net.state_dict()), f)
            info = dict(
                record,
                digest=p.digest(file),
                trace=trace,
                development=held,
                scores=diagnostics(net, dev, mode),
            )
            log.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
            print(prefix, info["parameters"], info["scores"]["learned"], flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--path", type=Path, default=MODEL)
    q.add_argument("--logs", type=Path, default=LOG)
    q.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    q.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    q.add_argument("--steps", type=int, default=UPDATES)
    run(**vars(q.parse_args()))
