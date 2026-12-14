"""Learn a single change-of-speed correction from observed wrist motion, without words."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from fiberjepa import tempo
from fiberjepa.rate import Rate

from ..packing import kinetic
from ..packing import protocol as p
from . import tempo_capture as data
from . import tempo_sensors as sensors

MODEL = Path("models/multimodal/tempo")
ROOT = data.ROOT / "rate"
SEEDS = (0, 42, 3072)
ARMS = {
    "joint": ("wrist", "video"),
    "video": ("video",),
    "pixels": ("pixels",),
    "simple": ("xyz", "pixels"),
    "unpaired": ("wrist", "video"),
    "detail": ("wrist_local", "video_local"),
}
STEPS = 1000


def filename(arm, seed):
    return f"rate_{arm}_{seed}"


def recordings(split):
    from . import tempo_detail

    patch = tempo_detail.load(split)
    obs = sensors.load(split)
    for sensor in tempo_detail.SOURCES:
        obs[sensor + "_local", "arc"] = patch[sensor, "L2"]
    return obs


def training(arm):
    obs = recordings("teach")
    domains = ARMS[arm]
    inputs = np.stack([obs[k, "arc"].reshape(-1, data.STEPS) for k in domains])
    target = obs["xyz", "arc"].reshape(-1, data.STEPS)
    if arm == "unpaired":
        target = target[np.random.default_rng(80531).permutation(len(target))]
    return torch.from_numpy(inputs).float(), torch.from_numpy(target).float()


def objective(z, y):
    # Penalize errors in fractions and cumulative progress at each tick.
    residual = (z - y) * z.shape[-1]
    return residual.square().mean() + 0.25 * residual.cumsum(-1).square().mean()


def fit(arm, seed):
    x, y = training(arm)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 274915)
    model = Rate()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    trace = []
    for i in range(STEPS):
        idx = torch.randint(len(y), (96,), generator=gen)
        which = torch.randint(2, idx.shape, generator=gen) % len(x)
        u, v = x[which, idx], y[idx]
        flip = torch.rand((len(idx), 1), generator=gen) < 0.5
        u, v = [torch.where(flip, j.flip(1), j) for j in (u, v)]
        loss = objective(model(u), v)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        rate = 0.0001 + 0.002 * (1 + math.cos(math.pi * i / (STEPS - 1)))
        optimizer.param_groups[0]["lr"] = rate
        optimizer.step()
        trace.append([float(loss.detach()), float(norm), rate])
    return model.eval(), np.array(trace)


def load(arm, seed):
    x = torch.load(MODEL / (filename(arm, seed) + ".pt"), map_location="cpu", weights_only=True)
    p.check(
        x["model"] == kinetic.SHA and x["arm"] == arm and x["seed"] == seed, "Unexpected rate model"
    )
    model = Rate()
    model.load_state_dict(x["weights"], strict=True)
    p.check(all(torch.isfinite(z).all() for z in model.parameters()), "Invalid rate")
    return model.eval()


@torch.inference_mode()
def apply(model, x):
    a = x.reshape(-1, x.shape[-1])
    z = torch.from_numpy(a).float()
    return model(z).double().numpy().reshape(x.shape)


def run(arm, seed):
    p.check(not data.LOCK.exists(), "Models already frozen")
    name = filename(arm, seed)
    dest = MODEL / (name + ".pt")
    log = ROOT / (name + ".npz")
    p.check(not dest.exists() and not log.exists(), "Already trained")
    model, trace = fit(arm, seed)
    packet = dict(model=kinetic.SHA, seed=seed, arm=arm, weights=model.state_dict())
    MODEL.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    torch.save(packet, dest)
    np.savez_compressed(log, trace=trace)
    net = load(arm, seed)
    ref = tempo.Directions(tempo.moments(sensors.load("teach")["xyz", "arc"]).mean(0))
    valid = recordings("check")
    counts = []
    for sensor in ("wrist", "video", "xyz", "pixels", "wrist_local", "video_local"):
        z = apply(net, valid[sensor, "arc"])
        expected = valid["xyz", "arc"]
        pred = ref.choice(ref.encode(tempo.moments(z)))
        counts.append(
            (
                sensor,
                int((pred == data.SEEN).sum()),
                round(np.abs(np.cumsum(z - expected, -1)).mean(), 4),
            )
        )
    print(name, sum(x.numel() for x in net.parameters()), counts, flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    q.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = q.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for s in args.seeds:
        for a in args.arms:
            run(a, s)
