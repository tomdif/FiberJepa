"""Assign two photographs to two paths. The predictor never sees an endpoint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from fiber.neural import NeuralFiber
from fiber.shared.control import load_weights
from fiber.shared.interface import sha256
from fiber.shared.model import SharedFiber, split
from fiber.shared.one import FiberOne
from fiber.shared.planner import expand

from .transcript import ROOT, TASKS, check

OUT = ROOT / "assignment"
SOURCE = Path("scratch/switch")
WEIGHTS = Path("models/shared")
CHANNELS = ("aligned", "residual", "total", "geometry")
CONDITIONS = ("flatten", "reverse", "swap", "bend")


def signature(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).digest()


def construct(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    check(ck["small"] is None and ck["step"] + 1 == ck["steps"], "Checkpoint")
    key = ck["config"].get("architecture")
    if key == "FiberOne":
        model, _ = load_weights(path)
    else:
        model = SharedFiber() if key == "SharedFiber" else NeuralFiber(**ck["config"])
        model.load_state_dict(ck["model"], strict=True)
    check(sum(p.numel() for p in model.parameters()) == ck["parameters"], "Parameters")
    return model.requires_grad_(False).eval().to(device)


def predict(net, start, bank):
    """One image, no past commands. Predict before encoding any target image."""
    n, k = bank.shape[:2]
    past = bank.new_zeros((n, 5, 5))
    if isinstance(net, NeuralFiber):
        c, z = net.obs(start)
        h = net.encode_action(past)
        c, z = net.rollout(expand(c, k), expand(z, k), expand(h, k), bank)
    else:
        x = net.obs(start)
        m = net.observe(x, x, past, torch.zeros_like(x[:, :1]))
        endpoint = net.rollout(expand(x, k), expand(m, k), bank)[..., -1, :]
        c, z = split(endpoint)
    return c, z


def distances(predicted, actual):
    """All 5×5 distances. Rows are predicted endpoint, columns actual image."""
    return (predicted[:, :, None].double() - actual[:, None].double()).square()


def matrices(net, start, bank, ends):
    c, z = predict(net, start, bank)
    dims = ends.shape[:2]
    images = ends.flatten(0, 1)
    if isinstance(net, NeuralFiber):
        ac, az = net.obs(images)
    else:
        ac, az = split(net.obs(images))
    dc = distances(c, ac.reshape(*dims, -1)).sum(-1)
    dz = distances(z, az.reshape(*dims, -1)).mean(-1)
    costs = [dc, dz, dc + dz]
    if isinstance(net, FiberOne):
        pred = net.features(torch.cat((c, z), dim=-1))
        # The observed target is the directly measured color distribution.
        geometry = net.obs.regions(images).reshape(*dims, -1)
        costs.append(distances(pred, geometry).mean(-1))
    return torch.stack(costs, 1)


def margins(costs):
    """Positive means a correct choice. Count assignment and individual goals."""
    check(costs.ndim == 4 and costs.shape[2:] == (5, 5), "Cost matrix")
    normal = costs[:, :, 1:, 0] - costs[:, :, :1, 0]
    modified = costs[:, :, 0, 1:] - costs[:, :, 1:, 1:].diagonal(axis1=-2, axis2=-1)
    return np.stack((normal, modified, normal + modified), -1)


def grade(values):
    return (values > 0).astype(float) + 0.5 * (values == 0)


def cases(path, task):
    with np.load(path, allow_pickle=False) as file:
        pack = {k: file[k] for k in file.files}
    a = pack["commands"]
    frames = pack["rgb"]
    check(a.shape == (64, 5, 25, 5) and np.isfinite(a).all() and np.abs(a).max() <= 1, "Actions")
    s = a.sum(2, dtype=np.float64)
    check(
        np.max(abs(s - s[:, :1])) < 3e-5 and (a[:, :, -5:] == a[:, :1, -5:]).all(), "Control match"
    )
    check(frames.shape == (64, 5, 6, 112, 112, 3) and frames.dtype == np.uint8, "RGB record")
    jitter = abs(frames[:, :, 0].astype(np.int16) - frames[:, :1, 0])
    measured = np.column_stack((jitter.max((1, 2, 3, 4)), jitter.mean((2, 3, 4)).max(1))).astype(
        np.float32
    )
    check(
        (measured[:, 0] <= 2).all()
        and (measured[:, 1] < 0.03).all()
        and np.array_equal(measured, pack["jitter"]),
        "Initial frames",
    )
    ids = np.column_stack([pack[k] for k in ("row", "episode", "start")])
    check(np.unique(ids[:, 1]).size == 64, "Unique validation episodes")
    goals = frames[:, :, -1]
    change = abs(goals[:, 1:].astype(np.int16) - goals[:, :1]).mean((2, 3, 4))
    meta = dict(
        ids=ids,
        difference=change,
        jitter=measured,
        rgb_sha=np.frombuffer(signature(frames), dtype=np.uint8),
    )
    return frames[:, 0, 0], a, goals, meta


@torch.inference_mode()
def run(models, device, source, dest, tasks):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    for path in models:
        net = construct(path, device)
        folder = dest / path.stem
        folder.mkdir(exist_ok=True, parents=True)
        for task in tasks:
            start, u, ends, info = cases(source / f"{task}.npz", task)
            result = folder / f"{task}.npz"
            data = [torch.as_tensor(t, device=device) for t in (start, u, ends)]
            costs = matrices(net, *data).cpu().numpy()
            check(np.isfinite(costs).all(), "Invalid cost")
            digest = np.frombuffer(bytes.fromhex(sha256(path)), dtype=np.uint8)
            with result.open("xb") as out:
                np.savez(out, **info, controls=u, costs=costs, ckpt=digest)
            score = grade(margins(costs))
            mask = info["difference"] >= 0.5
            print(
                path.stem,
                task,
                "all",
                score[:, :, :, 2].mean((0, 2)).round(3),
                "visible",
                mask.sum(),
                score.transpose(0, 2, 1, 3)[mask].mean(0).round(3).tolist() if mask.any() else [],
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models", type=Path, nargs="+")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    run(**vars(cli.parse_args()))
