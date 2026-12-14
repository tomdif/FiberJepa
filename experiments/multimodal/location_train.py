"""Train a shared mapping on multiscale evidence centers and coarse features."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from . import location_data as source
from . import potential_train as old
from .download import digest
from .robot_data import ensure

ROOT = old.ROOT.parent / "locations"
MODELS = old.MODELS.parent / "locations"
MODES = ("detail", "motion", "direct", "balanced", "centers")


def features(x, mode):
    ensure(x.size(-1) == 1536 and mode in MODES, "Bad input features")
    left = x[..., :768] if mode != "centers" else torch.zeros_like(x[..., :768])
    return torch.cat((left, x[..., 768:] * 4.0), -1)


def objective(net, b, axes, spec):
    if spec["condition"] != "balanced":
        return old.loss(net, b, axes, spec["mode"])
    group, target, words, extra = b
    a, z, plan, text, speech, supplement = net(group).chunk(6)
    _, r = old.potential.training_loss(z - a, plan, text, speech, target, axes[words])
    e = torch.nn.functional.smooth_l1_loss(supplement, extra, beta=0.1)
    c = torch.cat((r, e.view(1)))
    return (c.sum() + 3 * c[1]) / 8, c.detach()


def settings(name, mode):
    ensure(mode in MODES, "Unknown fit")
    parent = old.setting(name, mode if mode in ("motion", "direct") else "linked")
    return dict(
        **{**parent, "width": 1536, "hidden": 32},
        observations="multiscale",
        condition=mode,
        added=digest(__file__),
    )


def load(name, mode):
    path = MODELS / (name + "_" + mode + ".pt")
    record = torch.load(path, map_location="cpu", weights_only=True)
    ensure(record["spec"] == settings(name, mode), "Different potential")
    net = old.build(record["spec"])
    net.load_state_dict(record["model"])
    return net.eval()


def run(name, mode, device):
    spec = settings(name, mode)
    stem = name + "_" + mode
    dest = MODELS / (stem + ".pt")
    ensure(not dest.exists(), "Fit exists")
    old.data.precise(device, spec["seed"])
    d, info = source.read(name, device)
    for k in ("audio", "text", "rgb", "action", "extra"):
        d[k] = features(d[k], mode)
    net = old.build(spec).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=old.PEAK, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(spec["seed"] + 1)
    pool = torch.arange(len(d["audio"]), device=device)
    axes = torch.tensor(old.speech_world.AXES, device=device)
    trace = []
    block = []
    for step in range(old.STEPS):
        lr = old.train.schedule(step, old.STEPS, old.PEAK)
        for group in opt.param_groups:
            group["lr"] = lr
        b = old.batch(d, pool, g)
        opt.zero_grad(set_to_none=True)
        value, parts = objective(net, b, axes, spec)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        block.append(torch.cat((value.detach().view(1), parts, norm.view(1))))
        if (step + 1) % 256 == 0:
            values = torch.stack(block)
            ensure(bool(torch.isfinite(values).all()), "Nonfinite training")
            trace.append(
                dict(
                    step=step + 1,
                    rate=lr,
                    mean=values.double().mean(0).tolist(),
                    peak=float(values[:, -1].max()),
                )
            )
            block.clear()
            if (step + 1) % 2048 == 0:
                print(stem, step + 1, np.round(trace[-1]["mean"], 4), flush=True)
    ensure(all(torch.isfinite(v).all() for v in net.parameters()), "Bad weights")
    old.train.store(dest, dict(model=net.state_dict(), spec=spec))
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
    p.add_argument("name", choices=old.data.NAMES)
    p.add_argument("modes", nargs="+", choices=MODES)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    for mode in a.modes:
        run(a.name, mode, torch.device(a.device))
