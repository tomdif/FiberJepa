"""Fixed planes from interventions on development scenes. No language or recognition labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint

from . import compass
from .compass_world import ROOT
from .download import digest
from .robot_data import ensure, store

DEV = ROOT.parent / "rooms" / "dev.npz"
EPS = 0.125
RANDOM = 790120
HEADS = ("latent", "decoder")
FITS = ("pca", "endpoint", "derivative", "random")
GUIDED = ("gradient", "combined")


def centered(x):
    z = np.asarray(x, np.float64)
    if z.ndim != 3 or not np.isfinite(z).all():
        raise ValueError("Expected scenes, candidates and vectors")
    return (z - z.mean(1, keepdims=True)).reshape(-1, z.shape[-1])


def basis(rows):
    # SVD gives the same orthogonal projection for any nonsingular two-row mixing.
    a = np.asarray(rows, np.float64)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("Expected finite directions")
    _, s, v = np.linalg.svd(a, full_matrices=False)
    if s[1] < 1.0e-9 * s[0] or s[1] <= 0:
        raise ValueError("Fewer than two supported axes")
    q = v[:2].T.copy()
    # Deterministic signs are convenient for display. Distances are invariant to sign.
    q *= np.sign(q[np.abs(q).argmax(0), np.arange(2)])
    return q


def fit(motor, actual, difference):
    x = centered(motor)
    y = centered(actual)
    t = np.asarray(difference, np.float64)
    if t.shape != (len(motor), 4, x.shape[-1]) or actual.shape[:2] != motor.shape[:2]:
        raise ValueError("Unpaired scenes")
    derivative = (t[:, ::2] - t[:, 1::2]).mean(0) / (2 * EPS)
    return dict(
        pca=basis(x),
        endpoint=basis(y.T @ x),
        derivative=basis(derivative),
        random=basis(np.random.default_rng(RANDOM).normal(size=(2, x.shape[-1]))),
    )


def gradients(net, scene, programs):
    """Differentiate the two coordinate readouts with respect to the normalized state query."""
    z = []

    def capture(module, args, out):
        q = out.detach().requires_grad_()
        z.append(q)
        return q

    hook = net.finish.register_forward_hook(capture)
    try:
        prediction = net.candidates(scene, [("state", 8)], programs)
    finally:
        hook.remove()
    ensure(len(z) == 1, "More than one forecast")
    q = z[0]

    def sensitivities(y):
        rows = [torch.autograd.grad(y[..., i].sum(), q, retain_graph=True)[0] for i in range(2)]
        return torch.stack(rows).squeeze(2).detach().numpy()

    return sensitivities(net.numeric(q)), sensitivities(prediction.values)


def extract(pack, world):
    net = pack.model
    net.requires_grad_(False)
    cal = pack.calibration["tworoom"]
    state = cal.normalize("state", torch.tensor(world["state"])).repeat_interleave(2, 0)
    pictures = torch.tensor(world["images"]).flatten(0, 1)
    endpoints = cal.normalize("state", torch.tensor(world["trajectory"]).flatten(0, 1)[:, :, -1, :])
    programs = torch.tensor(world["plan"]).repeat_interleave(2, 0)
    local = torch.tensor([[EPS, 0], [-EPS, 0], [0, EPS], [0, -EPS]], dtype=programs.dtype)
    straight = local[:, None].expand(4, 8, 2)
    records = []
    for i in range(0, len(state), 32):
        span = slice(i, i + 32)
        scene = net.observe({"state": Signal.now(state[span]), "rgb": Signal.now(pictures[span])})
        pred = compass.forecast(net, scene, programs[span], True)
        nearby = compass.forecast(net, scene, straight.expand(len(state[span]), -1, -1, -1), True)
        actual = net.target({"state": Signal.now(endpoints[span].flatten(0, 1))}).reshape(
            len(state[span]), 8, -1
        )
        grad, full = gradients(net, scene, programs[span])
        row = dict(
            gradient=grad.transpose(1, 0, 2),
            combined=full.transpose(1, 0, 2),
            actual=actual.numpy(),
        )
        for field in HEADS:
            row[field] = pred[field].numpy()
            row[field + "_diff"] = nearby[field].numpy()
        records.append(row)
    return {k: np.concatenate([z[k] for z in records]) for k in records[0]}


def derive(data):
    result = {}
    for field in HEADS:
        fitted = fit(data[field], data["actual"], data[field + "_diff"])
        result.update({field + "_" + k: v for k, v in fitted.items()})
    result.update({"decoder_" + k: basis(data[k].mean(0, dtype=np.float64)) for k in GUIDED})
    return result


def write(name):
    path = Path("models/multimodal") / (name + ".pt")
    pack = load_checkpoint(path, device="cpu")
    with np.load(DEV, allow_pickle=False) as f:
        data = extract(pack, dict(f))
    params = derive(data)
    dest = ROOT / "axes" / (name + ".npz")
    store(dest, **params)
    stats = dict(
        model=digest(path),
        dev=digest(DEV),
        code=digest(Path(__file__)),
        file=digest(dest),
        torch=str(torch.__version__),
        option=RANDOM,
        step=EPS,
        variance={},
    )
    for k, q in params.items():
        x = centered(data[k.split("_")[0]])
        stats["variance"][k] = float(np.square(x @ q).sum() / np.square(x).sum())
    dest.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(name, {k: round(v, 4) for k, v in stats["variance"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="+", choices=compass.NAMES)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for n in p.parse_args().name:
        write(n)
