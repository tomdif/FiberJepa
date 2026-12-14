"""Fit one potential to observed transitions, controls and equivalent requests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import potential

from . import potential_data as data
from . import speech_world, train
from .download import digest
from .robot_data import ensure

MODELS = data.MODELS / "potential"
ROOT = Path("results/multimodal/potential")
MODES = ("linked", "direct", "linear", "old_words", "motion", "language")
STEPS = 8192
BATCH = 256
PEAK = 0.002
SEED = 351126


def setting(name, mode):
    ensure(name in data.NAMES and mode in MODES, "Unregistered condition")
    return dict(
        model=name,
        mode=mode,
        seed=SEED + int(name.rsplit("_s", 1)[1]),
        width=192,
        hidden=0 if mode == "linear" else 256,
        peak=PEAK,
        steps=STEPS,
        batch=BATCH,
        source=digest(__file__),
        code=digest(potential.__file__),
    )


def build(spec):
    return potential.Potential(spec["width"], hidden=spec["hidden"])


def load(name, mode, device="cpu"):
    path = MODELS / (name + "_" + mode + ".pt")
    record = torch.load(path, map_location="cpu", weights_only=True)
    ensure(record["spec"] == setting(name, mode), "Different parameters")
    net = build(record["spec"])
    net.load_state_dict(record["model"])
    return net.to(device).eval()


def batch(d, pool, rng):
    device = d["spoken"].device

    def idx(n):
        return torch.randint(n, (BATCH,), device=device, generator=rng)

    i = idx(len(d["action"]))
    j = pool[idx(len(pool))]
    k = idx(len(d["extra"]))
    words = d["spoken"][j]
    group = torch.cat(
        (
            d["rgb"][d["links"][0, i]],
            d["rgb"][d["links"][1, i]],
            d["action"][i],
            d["text"][words],
            d["audio"][j],
            d["extra"][k],
        )
    )
    return group, d["program"][i], words % 4, d["random_program"][k]


def loss(net, b, axes, mode):
    group, target, words, extra = b
    a, z, plan, text, speech, supplement = net(group).chunk(6)
    _, r = potential.training_loss(
        z - a, plan, text, speech, target, axes[words], direct=mode == "direct"
    )

    e = torch.nn.functional.smooth_l1_loss(supplement, extra, beta=0.1)
    c = torch.cat((r, e.view(1)))
    if mode == "language":
        value = c[2:4].mean()
    elif mode == "motion":
        value = (c[0] + c[1] + c[4]) / 3
    else:
        value = c.mean()
    return value, c.detach()


def train_one(name, mode, d, info, device):
    spec = setting(name, mode)
    stem = name + "_" + mode
    dest = MODELS / (stem + ".pt")
    ensure(not dest.exists(), "Fit exists")
    data.precise(device, spec["seed"])
    net = build(spec).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=PEAK, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(spec["seed"] + 1)
    pool = (
        torch.where(d["common"])[0]
        if mode == "old_words"
        else torch.arange(len(d["audio"]), device=device)
    )
    axes = torch.tensor(speech_world.AXES, device=device)
    trace = []
    predictions = []
    for step in range(STEPS):
        lr = train.schedule(step, STEPS, PEAK)
        for group in opt.param_groups:
            group["lr"] = lr
        inputs = batch(d, pool, g)
        opt.zero_grad(set_to_none=True)
        value, stats = loss(net, inputs, axes, mode)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        predictions.append(torch.cat((value.detach().view(1), stats, norm.view(1))))
        if (step + 1) % 256 == 0:
            values = torch.stack(predictions)
            ensure(bool(torch.isfinite(values).all()), "Nonfinite training")
            trace.append(
                dict(
                    step=step + 1,
                    rate=lr,
                    mean=values.double().mean(0).tolist(),
                    peak=float(values[:, -1].max()),
                )
            )
            predictions.clear()
            if (step + 1) % 2048 == 0:
                print(stem, step + 1, np.round(trace[-1]["mean"], 4), flush=True)
    ensure(all(torch.isfinite(v).all() for v in net.parameters()), "Nonfinite weights")
    train.store(dest, dict(model=net.state_dict(), spec=spec))
    log = ROOT / "train" / (stem + ".json")
    log.parent.mkdir(parents=True, exist_ok=True)
    record = dict(
        model=digest(dest),
        spec=spec,
        cache=info,
        parameters=sum(p.numel() for p in net.parameters()),
        n_voice=len(pool),
        terms=["overall", "motion", "transition", "writing", "voice", "additional", "grad_norm"],
        trace=trace,
    )
    log.write_text(json.dumps(record, indent=2) + "\n")
    print(stem, record["model"], record["parameters"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=data.NAMES)
    p.add_argument("modes", nargs="+", choices=MODES)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    device = torch.device(a.device)
    d, info = data.read(a.model, device)
    for mode in a.modes:
        train_one(a.model, mode, d, info, device)
