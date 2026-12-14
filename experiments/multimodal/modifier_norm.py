"""Separate physical channel statistics from linear alignment of command summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa.modifier import Readout, codes
from fiberjepa.steering import CHECKPOINT

from . import modifier_fit as ref
from . import modifier_lock as original
from .download import digest
from .robot_data import ensure

MODES = ("separate", "rotation", "shuffled")
ROOT = Path("results/multimodal/modifier_norm")
WEIGHTS = Path("models/multimodal/modifier_norm")
LOCK = Path("benchmarks/multimodal/frozen/modifier_norm.json")


def estimate(x, mode):
    if mode not in MODES or x.ndim != 3 or len(x) < 2:
        raise ValueError("Expected aligned text, voices and a known fit")
    a = x[0].double()
    b = x[1:].flatten(0, 1).double()
    mean = torch.stack((a.mean(0), b.mean(0)))
    std = torch.stack([v.std(0, correction=0) for v in (a, b)]).clamp_min(0.0001)
    transform = dict(mean=mean.float().numpy(), std=std.float().numpy())
    if mode != "separate":
        text = (a - mean[0]) / std[0]
        voice = (x[1:].double().mean(0) - mean[1]) / std[1]
        if mode == "shuffled":
            voice = voice[np.random.default_rng(72164).permutation(len(voice))]
        u, _, v = np.linalg.svd((text.T @ voice).numpy(), full_matrices=False)
        transform["orthogonal"] = (u @ v).astype(np.float32)
    return transform


def standardize(x, params):
    m, s = torch.from_numpy(params["mean"]), torch.from_numpy(params["std"])
    z = (x[0] - m[0]) / s[0]
    if "orthogonal" in params:
        z = z @ torch.from_numpy(params["orthogonal"])
    return torch.cat((z[None], (x[1:] - m[1]) / s[1]))


def train():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    ensure(not LOCK.exists(), "An existing comparison has already been frozen")
    ROOT.mkdir(parents=True, exist_ok=True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    x, tokens, y = ref.cached("balance")
    for mode in MODES:
        params = estimate(x, mode)
        np.savez_compressed(ROOT / (mode + ".npz"), **params)
        data = standardize(x, params), tokens, y
        for seed in ref.SEEDS:
            head, trace = ref.fit(data, "patches", seed)
            name = f"{mode}_{seed}"
            torch.save(
                dict(
                    checkpoint=CHECKPOINT,
                    seed=seed,
                    transform=mode,
                    variant="patches",
                    model=head.state_dict(),
                ),
                WEIGHTS / (name + ".pt"),
            )
            np.savez_compressed(ROOT / (name + ".npz"), trace=trace)
            print(name, trace[-1, 0], flush=True)


def identities():
    original.run()
    weights = {}
    traces = {}
    for mode in MODES:
        file = ROOT / (mode + ".npz")
        traces[mode] = digest(file)
        with np.load(file, allow_pickle=False) as f:
            ensure(
                f["mean"].shape == f["std"].shape == (2, 320)
                and (f["std"] > 0).all()
                and all(np.isfinite(v).all() for v in f.values()),
                "Invalid scales",
            )
            ensure(("orthogonal" in f) == (mode != "separate"), "Invalid map choice")
            if mode != "separate":
                q = f["orthogonal"].astype(float)
                np.testing.assert_allclose(q.T @ q, np.eye(320), rtol=0, atol=1e-6)
        for seed in ref.SEEDS:
            name = f"{mode}_{seed}"
            src = WEIGHTS / (name + ".pt")
            weights[name] = digest(src)
            Readout.restore(src, sha256=weights[name])
            archive = torch.load(src, map_location="cpu", weights_only=True)
            ensure(
                archive["transform"] == mode
                and archive["seed"] == seed
                and archive["variant"] == "patches",
                "Wrong fit",
            )
            path = ROOT / (name + ".npz")
            traces[name] = digest(path)
            with np.load(path, allow_pickle=False) as f:
                ensure(
                    f["trace"].shape == (ref.STEPS, 3) and np.isfinite(f["trace"]).all(),
                    "Incomplete fit",
                )
    return dict(
        weights=weights,
        training=traces,
        parent=digest(original.LOCK),
        code={
            k: digest(Path(__file__).with_name(k + ".py"))
            for k in ("modifier_norm", "modifier_fresh", "modifier_followup")
        },
    )


@torch.inference_mode()
def predict(head, x, tokens):
    logits = torch.stack([head(f, t)[0] for f, t in zip(x, tokens, strict=True)])
    return logits.numpy(), codes(logits.flatten(0, 1)).reshape(len(x), -1).numpy()


def verify(write=False):
    expected = identities()
    if write:
        ensure(not LOCK.exists() and not (ROOT / "fresh").exists(), "Already evaluated")
        LOCK.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n")
    ensure(expected == json.loads(LOCK.read_text()), "Study changed")
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", action="store_true")
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    if a.train:
        train()
    else:
        print(verify(a.write)["weights"])
