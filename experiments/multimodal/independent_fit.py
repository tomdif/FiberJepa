"""Train independent observation encoders. Only group numbers and one sensor are read."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal
from fiber.multimodal.model import Config, Encoder

from . import spoken, train
from .download import digest
from .robot_data import ensure

ROOT = Path("results/multimodal/independent")
MODELS = Path("models/multimodal/independent")
SENSORS = ("rgb", "text", "audio")
SEEDS = (0, 42, 3072)
KINDS = {"rgb": "rgb", "text": "text", "audio": "audio", "text_same": "text", "audio_same": "audio"}
CFG = Config(latent=32)
STEPS = 8192
BATCH = 256
PEAK = 0.0005


def settings(mode, seed):
    sensor = KINDS[mode]
    base = 3518901 + 100 * seed + 10 * SENSORS.index(sensor)
    return dict(
        mode=mode,
        sensor=sensor,
        seed=seed,
        initial=base,
        draw=base + 1,
        mask=base + 2,
        steps=STEPS,
        batch=BATCH,
        peak=PEAK,
        config=asdict(CFG),
        source=digest(spoken.data.INDEX),
        code={
            **train.source_hashes(),
            "sampling": digest(spoken.__file__),
            "fit": digest(__file__),
        },
    )


def load(sensor):
    """Keep raw inputs from other modalities out of each training process."""
    folder = spoken.data.ROOT / "train"
    record = json.loads(spoken.data.INDEX.read_text())
    spec = record["splits"]["train"]
    ensure(digest(spoken.data.PIN) == record["source"], "Different corpus")
    for key in (sensor + ".npy", "links.npz"):
        ensure(digest(folder / key) == spec["files"][key], "Corrupt input")
    with np.load(folder / "links.npz", allow_pickle=False) as f:
        owner = f["owner"]
    raw = np.load(folder / (sensor + ".npy"), mmap_mode="r", allow_pickle=False)
    ensure(
        len(raw) == spec["images" if sensor == "rgb" else "recordings"]
        and raw.dtype == np.uint8
        and (np.diff(owner) >= 0).all()
        and len(owner) == spec["recordings"]
        and np.array_equal(np.unique(owner), np.arange(spec["images"])),
        "Input ownership",
    )
    return owner, raw


def groups(owner):
    n = np.bincount(owner)
    start = n.cumsum() - n
    photos = np.flatnonzero(n >= 2)
    return photos, start, n


def draw(table, rng, batch=BATCH):
    """Uniform picture then two distinct rows, no other sensor needed."""
    photos, start, n = table
    selected = rng.choice(photos, size=batch, replace=False)
    first = rng.integers(n[selected])
    other = rng.integers(n[selected] - 1)
    second = other + (other >= first)
    return selected, first + start[selected], second + start[selected]


def views(raw, mode, rows, g, device):
    photo, left, right = rows
    sensor = KINDS[mode]
    if mode.endswith("_same"):
        right = left
    keys = np.tile(photo, 2) if sensor == "rgb" else np.concatenate((left, right))
    v = torch.from_numpy(raw[keys]).to(device=device)
    if sensor == "rgb":
        x = spoken.augmented_crop(v, g)
        flip = torch.rand(len(x), 1, 1, 1, generator=g, device=device) < 0.5
        return Signal.now(torch.where(flip, x.flip(2), x))
    if sensor == "audio":
        return Signal(spoken.augment_audio(v, g))
    mask = torch.rand(v.shape, generator=g, device=device) < 0.15
    # Replace bytes by the reserved 256 value, without changing padding or length.
    x = v.long().masked_fill(mask & (v != 0), 256)
    return Signal(x, (x != 0).any(-1))


def encode(net, sensor, signal):
    memory = net({sensor: signal}, check=False)
    return net.key(memory.slots.mean(1)).float()


def objective(z):
    """Identity prediction across two views with a per-view whitening penalty."""
    a, b = z.float().chunk(2)
    mean_square = (a - b).square().mean()
    ident = torch.eye(z.size(1), device=z.device)

    def regularize(x):
        mu = x.mean(0)
        y = x - mu
        cov = (y.T @ y) / (len(x) - 1)
        return mu.square().mean(), (cov - ident).square().sum() / x.size(1)

    ma, va = regularize(a)
    mb, vb = regularize(b)
    center = (ma + mb) / 2
    penalty = (va + vb) / 2
    total = mean_square + center + 2 * penalty
    return total, torch.stack((total, mean_square, center, penalty))


def run(mode, seed, owner, raw, device):
    spec = settings(mode, seed)
    name = f"{mode}_{seed}"
    final = MODELS / (name + ".pt")
    path = ROOT / "train" / (name + ".json")
    ensure(not path.exists() and not final.exists(), "Refusing to replace completed fit")
    train.setup(device, spec["initial"])
    rng = np.random.default_rng(spec["draw"])
    g = torch.Generator(device=device).manual_seed(spec["mask"])
    net = Encoder(CFG).to(device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=PEAK, weight_decay=0.04, fused=device.type == "cuda"
    )
    table = groups(owner)
    full = hashlib.sha256()
    for v in table:
        full.update(v.astype("<i8", copy=False).tobytes())
    paired = hashlib.sha256()
    stats = []
    trace = []
    start = time.monotonic()
    for j in range(STEPS):
        rate = train.schedule(j, STEPS, PEAK)
        opt.param_groups[0]["lr"] = rate
        rows = draw(table, rng)
        paired.update(np.asarray(rows, dtype="<i8").tobytes())
        signal = views(raw, mode, rows, g, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            z = encode(net, spec["sensor"], signal)
        loss, metrics = objective(z)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        stats.append(torch.cat((metrics.detach(), norm.detach()[None])))
        if j == 0 or (j + 1) % 256 == 0:
            block = torch.stack(stats).float().cpu().numpy()
            ensure(np.isfinite(block).all(), "Nonfinite optimization")
            m = block.mean(0)
            elapsed = time.monotonic() - start
            trace.append(
                dict(
                    step=j + 1,
                    seconds=elapsed,
                    rate=rate,
                    metrics=m.tolist(),
                    peak=float(block[:, -1].max()),
                )
            )
            stats = []
            print(
                name,
                "step",
                j + 1,
                "loss",
                round(float(m[0]), 5),
                "views",
                round(float(m[1]), 5),
                "covariance",
                round(float(m[3]), 5),
                "s/step",
                round(elapsed / (j + 1), 4),
                flush=True,
            )
    weights = {k: x.detach().cpu() for k, x in net.state_dict().items()}
    ensure(all(torch.isfinite(t).all() for t in weights.values()), "Nonfinite weights")
    train.store(final, dict(spec=spec, weights=weights))
    meta = dict(
        spec=spec,
        torch=str(torch.__version__),
        precision="bf16" if device.type == "cuda" else "fp32",
        model=digest(final),
        rows=paired.hexdigest(),
        table=full.hexdigest(),
        photos=len(table[0]),
        observations=len(raw),
        parameters=sum(p.numel() for p in net.parameters()),
        active_parameters=sum(p.numel() for p in net.parameters() if p.grad is not None),
        metrics=["total", "discrepancy", "mean", "covariance", "gradient_norm"],
        trace=trace,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
    print("Final", name, meta["model"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", choices=tuple(KINDS), nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    sensor = KINDS[a.modes[0]]
    ensure(all(KINDS[k] == sensor for k in a.modes), "Only one sensor per process")
    owner, raw = load(sensor)
    for seed in a.seeds:
        for mode in a.modes:
            run(mode, seed, owner, raw, torch.device(a.device))
