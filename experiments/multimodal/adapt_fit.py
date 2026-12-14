"""Learn one interpolating coefficient from realized forecasts and simulated sensors.

Train the interpolation module only. Cache the candidate displacements,
embeddings and small local descriptors from exactly the same code as inference.
No test query, development series or source index is an input to this layer.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from fiber.multimodal import FiberJEPA, Signal, load_checkpoint
from fiber.multimodal.adaptive import Options
from fiber.multimodal.dynamics import STEPS, WINDOW
from fiber.multimodal.signals import CHANNELS

from . import bridge, bridge_data, prior, processes, refine, streams, train
from .download import digest
from .robot_data import ensure

ROOT = Path("results/multimodal/adaptive")
SETTINGS = dict(seed=341, steps=6144, batch=256, lr=0.001, samples=16384, chunk=128)


class Examples(NamedTuple):
    options: Options
    target: torch.Tensor
    scale: torch.Tensor


def code():
    names = ("processes", "prior", "refine", "adapt_fit", "bridge", "bridge_data")
    scripts = [Path("experiments/multimodal") / (k + ".py") for k in names]
    return {**train.source_hashes(), **{str(p): digest(p) for p in scripts}}


def extend(parent, statistics):
    ensure(parent.config.refinement == "latent", "Expected a conditioned numeric readout")
    model = FiberJEPA(replace(parent.config, refinement="adaptive"))
    loaded = model.load_state_dict(parent.state_dict(), strict=False)
    extra = {
        k for k in model.state_dict() if k.startswith(("refiner.statistics.", "refiner.blend."))
    }
    ensure(
        set(loaded.missing_keys) == extra and extra and not loaded.unexpected_keys,
        "Incomplete transfer",
    )
    model.refiner.statistics.load_state_dict(statistics.state_dict(), strict=True)
    model.eval().requires_grad_(False)
    model.refiner.blend.requires_grad_(True)
    return model


def expand_numeric(ds, history, rows, extend):
    """Add up to 64 preceding measurements without crossing an episode boundary."""
    d = ds.data
    lag = torch.arange(1 - WINDOW, 1, device=rows.device)
    idx = rows[:, None] + lag
    valid = idx >= 0
    idx = idx.clamp_min(0)
    valid = valid & (d["episode"][idx] == d["episode"][rows, None])
    valid = valid & (d["step"][idx] == d["step"][rows, None] + lag)
    keep = extend[:, None] | (lag[None] >= -streams.lookback(ds.name))
    valid = valid.flip(1).long().cummin(1).values.flip(1).bool()
    mask = valid & keep
    ensure(mask[:, -2:].all(), "Missing adjacent training observations")
    return {
        k: Signal(d[k][idx].masked_fill(~mask[:, :, None], 0), mask, lag)
        if k in ("state", "touch")
        else item
        for k, item in history.items()
    }


def natural(ds, n, chunk, g, spec):
    rows = ds.random(n, g)
    for k in ("episode", "step"):
        ds.data[k] = ds.data[k].long()
    longer = torch.rand(n, device=ds.device, generator=g) > 0.5
    active = torch.rand(n, device=ds.device, generator=g) > 0.25
    spec.update(
        rows=refine.checksum(rows),
        longer=refine.checksum(longer),
        active=refine.checksum(active),
        training=ds.sha256,
    )
    for ids, extend, has in zip(
        rows.split(chunk), longer.split(chunk), active.split(chunk), strict=True
    ):
        w = ds.window(ids)
        history = expand_numeric(ds, w.history, ids, extend)
        future = {k: w.future[k] for k in ("state", "touch") if k in w.future}
        yield history, future, w.plan, has if w.plan is not None else None


def demonstrations(n, chunk, g, spec):
    ds = bridge.load("train")
    device = g.device
    rows = torch.randint(len(ds.clips["episode"]), (n,), device=device, generator=g)
    spec.update(rows=refine.checksum(rows), training=digest(bridge_data.INDEX))
    for ids in rows.split(chunk):
        all_signals = ds.observe(ids.cpu().numpy(), device)
        current = bridge.prefix(all_signals)
        targets = torch.tensor(STEPS, device=device) - STEPS[-1] - 1
        future = all_signals["state"].values[:, targets]
        ensure(
            all_signals["state"].present[:, targets].all()
            and current["state"].present[:, -2:].all(),
            "Missing bridge training values",
        )
        yield current, dict(state=future), None, None


def synthetic(n, chunk, g, spec):
    device = g.device
    spec.update(training=digest(Path(processes.__file__)))
    for start in range(0, n, chunk):
        m = min(chunk, n - start)
        x, valid, t, y = processes.sample(m, g, dimensions=CHANNELS)
        x = x.reshape(m, CHANNELS, WINDOW).transpose(1, 2)
        valid = valid.reshape(m, CHANNELS, WINDOW).transpose(1, 2)
        y = y.reshape(m, CHANNELS, len(STEPS)).transpose(1, 2)
        count = torch.randint(1, CHANNELS + 1, (m, 1), generator=g, device=device)
        active = torch.arange(CHANNELS, device=device)[None, :] < count
        mask = valid & active[:, None]
        history = {"state": Signal(x, channels=mask, times=t[:m])}
        yield history, dict(state=y), None, None


@torch.no_grad()
def cache(model, iterator, spec):
    observations = []
    targets = []

    def capture(module, args):
        observations.append(args[0])

    hook = model.refiner.blend.register_forward_pre_hook(capture)
    try:
        for obs, future, plan, present in iterator:
            ask = [(k, h) for k in future for h in STEPS]
            model(obs, ask, plan, present=present, check=False)
            truth = []
            for k, y in future.items():
                delta = y - obs[k].values[:, -1:]
                truth.append(F.pad(delta, (0, CHANNELS - y.size(-1))))
            targets.append(torch.cat(truth, 1))
    finally:
        hook.remove()
    data = Options(*(torch.cat(xs) for xs in zip(*observations, strict=True)))
    y = torch.cat(targets)
    ensure(data.valid.shape == y.shape and data.valid.any(-1).all(), "Training masks")
    ensure(all(t.isfinite().all() for t in (*data, y)), "Invalid training features")
    scale = (
        ((y.square() * data.valid).sum(0) / data.valid.sum(0).clamp_min(1)).sqrt().clamp(0.02, 2)
    )
    spec.update(
        rows_used=len(y),
        measured=int(data.valid.sum()),
        scale=scale.tolist(),
        truth=refine.checksum(y),
    )
    return Examples(data, y, scale)


def objective(gate, samples, idx):
    obs = Options(*(k.index_select(0, idx) for k in samples.options))
    truth = samples.target.index_select(0, idx)
    weight = gate.coefficient(obs)
    combined = torch.lerp(obs.physics, obs.series, weight)

    def loss(x):
        r = (x - truth) / samples.scale
        values = F.smooth_l1_loss(r, torch.zeros_like(r), beta=0.4, reduction="none")
        return (values * obs.valid).sum() / obs.valid.sum()

    return loss(combined), loss(obs.physics), loss(obs.series), weight.sum() / obs.valid.sum()


def optimize(module, sets, device, seed, steps, batch, lr):
    rng = np.random.default_rng([74625, seed])
    g = torch.Generator(device=device).manual_seed(8614 + seed)
    opt = torch.optim.AdamW(
        module.parameters(),
        lr=lr,
        betas=(0.9, 0.97),
        weight_decay=0.01,
        fused=device.type == "cuda",
    )
    trace = []
    start = time.perf_counter()
    for i in range(steps):
        if i % len(sets) == 0:
            order = rng.permutation(list(sets))
        name = str(order[i % len(sets)])
        record = sets[name]
        idx = torch.randint(len(record.target), (batch,), device=device, generator=g)
        rate = train.schedule(i, steps, lr)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        loss, earlier, scalar, weight = objective(module, record, idx)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
        probe = (i + 1) % 64 == 0 or i + 1 in (1, 16, steps)
        if probe:
            before = torch.cat([p.detach().flatten() for p in module.parameters()])
        opt.step()
        values = torch.stack((loss.detach(), earlier, scalar, weight.detach(), norm)).tolist()
        ensure(all(math.isfinite(v) for v in values), "Invalid training step")
        row = dict(
            step=i + 1,
            source=name,
            lr=rate,
            loss=values[0],
            parent=values[1],
            scalar=values[2],
            mix=values[3],
            gradient=values[4],
        )
        if probe:
            after = torch.cat([p.detach().flatten() for p in module.parameters()])
            row["relative_update"] = float((after - before).norm() / before.norm().clamp_min(1e-6))
        trace.append(row)
        if (i + 1) % 512 == 0 or i + 1 in (1, 16, steps):
            print(
                "step",
                i + 1,
                name,
                round(row["loss"], 5),
                "share",
                round(row["mix"], 4),
                "seconds",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    return trace


def fit(a):
    ensure(a.name.replace("_", "").isalnum(), "Invalid export name")
    output = a.output / (a.name + ".pt")
    log = a.logs / (a.name + ".json")
    ensure(not output.exists() and not log.exists(), "Output exists")
    device = torch.device(a.device)
    settings = SETTINGS.copy()
    if a.smoke:
        settings.update(samples=16, batch=16, chunk=8, steps=26)
    train.setup(device, settings["seed"])
    parent = load_checkpoint(a.parent, sha256=a.sha256)
    model = extend(parent.model, prior.load(a.prior, a.statistics)).to(device)
    spec = dict(
        **settings,
        parent=parent.info["sha256"],
        statistics=a.statistics,
        code=code(),
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        torch=str(torch.__version__),
        sources={},
    )
    names = [
        k for k in streams.ALL if k in parent.calibration and "state" in parent.calibration[k].stats
    ]
    names.append("synthetic")
    if parent.info.get("integration", {}).get("pairing", "none") != "none":
        names.append("bridge")
    sets = {}
    for i, k in enumerate(names):
        g = torch.Generator(device=device).manual_seed(settings["seed"] + 2683 * i)
        info = spec["sources"][k] = {}
        args = (settings["samples"], settings["chunk"], g, info)
        if k == "synthetic":
            iterator = synthetic(*args)
        elif k == "bridge":
            iterator = demonstrations(*args)
        else:
            ds = streams.load(k, device=device, cache=a.media_cache)
            ensure(
                parent.info["training"][k] == ds.sha256 and ds.stats == parent.calibration[k].stats,
                "Changed parent data",
            )
            iterator = natural(ds, *args)
            del ds
        sets[k] = cache(model, iterator, info)
        print(k, info["rows_used"], info["measured"], flush=True)
    trace = optimize(
        model.refiner.blend,
        sets,
        device,
        settings["seed"],
        settings["steps"],
        settings["batch"],
        settings["lr"],
    )
    packet = torch.load(a.parent, map_location="cpu", weights_only=True)
    ensure(digest(a.parent) == a.sha256, "Parent changed")
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    ensure(
        all(torch.equal(state[k], v) for k, v in packet["model"].items()),
        "Changed existing weights",
    )
    count = sum(p.numel() for p in model.parameters())
    packet.update(model=state, config=asdict(model.config), count=count, adaptive=spec)
    train.store(output, packet)
    child = load_checkpoint(output)
    ensure(child.info["adaptive"] == spec, "Export changed")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as f:
        json.dump(
            dict(config=spec, count=count, checkpoint=child.info["sha256"], trace=trace),
            f,
            allow_nan=False,
            separators=(",", ":"),
        )
        f.write("\n")
    print("Complete", output, count, child.info["sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--statistics", required=True)
    p.add_argument("--prior", type=Path, default=Path("models/multimodal/scalar_dynamics.pt"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--name", required=True)
    p.add_argument("--logs", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, default=Path("models/multimodal"))
    p.add_argument("--media-cache", type=Path, default=Path("scratch/media59"))
    p.add_argument("--smoke", action="store_true")
    fit(p.parse_args())
