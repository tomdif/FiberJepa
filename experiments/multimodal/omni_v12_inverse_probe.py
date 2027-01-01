"""Train-replay diagnostic only. Does the inverse policy use visible goal changes?"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .omni_v12_control import DirectJEPA, file_digest, save_json


def scores(pred, target):
    # Predictability for each component of a six-step integral. Include a mean
    # null and expose very small predicted changes, even if action MAE is good.
    pred, target = pred.double(), target.double()
    var = target.var(0, unbiased=False).clamp_min(1e-10)
    err = pred - target
    ratio = pred.std(0, unbiased=False) / var.sqrt()
    return dict(
        r2=(1 - err.square().mean(0) / var).tolist(), amplitude=ratio.tolist(), mae=err.abs().mean(0).tolist()
    )


@torch.inference_mode()
def measure(model, images, actions, layout, dev, gap, count):
    rng = np.random.default_rng(2287)
    n = model.chunk
    h = model.history
    parts = []
    for i in range(0, count, 128):
        b = min(128, count - i)
        ep = rng.integers(len(layout[1]) if layout else len(images), size=b)
        t = rng.integers(h, layout[1][ep] - gap if layout else images.shape[1] - gap, size=b)
        grid = t[:, None] + np.array([0, gap])[None]
        hist = t[:, None] + np.arange(-h, n)[None]
        if layout:
            off = layout[0][ep, None]
            rgb = images[off + grid]
            u = actions[off + hist]
        else:
            rgb = images[ep[:, None], grid]
            u = actions[ep[:, None], hist]
        code = model.encoder(torch.from_numpy(rgb).flatten(0, 1).to(dev)).reshape(b, 2, -1)
        start, goal = code.unbind(1)
        prev = torch.from_numpy(u[:, :h]).to(dev)
        empty = torch.zeros_like(prev)
        start_prediction = model.commands(start, goal, empty)
        usual = model.commands(start, goal, prev)
        stay = model.commands(start, start, empty)
        no_goal = model.commands(start, start, prev)
        reverse = model.commands(goal, start, empty)
        parts.append(
            torch.stack([torch.from_numpy(u[:, h:]).to(dev), start_prediction, usual, stay, no_goal, reverse])
            .sum(2)
            .cpu()
        )
    target, first, full, stay, no_goal, reverse = torch.cat(parts, 1).unbind(0)
    return dict(
        pairs=count,
        gap=gap,
        chunk=n,
        from_rest=scores(first, target),
        with_history=scores(full, target),
        repeated_goal_with_history=scores(no_goal, target),
        self_goal_abs=stay.abs().mean(0).tolist(),
        odd=scores((first - reverse) * 0.5, target),
    )


def run(a):
    spec = json.loads(a.index.read_text())
    fp = file_digest(a.index)
    if json.loads((a.cache / "progress.json").read_text()) != {
        "split": fp,
        "processed": len(spec["splits"]["train"]),
    }:
        raise ValueError("Replay mismatch")
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.05)
    layout = None
    if "lengths" in spec:
        lengths = np.asarray(spec["lengths"])
        layout = lengths.cumsum() - lengths, lengths
    images = np.load(a.cache / "rgb.npy", "r")
    actions = np.load(a.cache / "actions.npy", "r")
    for f in a.models:
        ck = torch.load(f, map_location="cpu", weights_only=True)
        if ck["meta"]["index_sha256"] != fp:
            raise ValueError("Wrong dataset")
        m = DirectJEPA(**ck["cfg"])
        m.load_state_dict(ck["state"])
        m.eval().to(dev, memory_format=torch.channels_last)
        out = dict(
            task=spec["task"],
            source=file_digest(Path(__file__)),
            model_sha=file_digest(f),
            data_split="training",
            results=[],
        )
        for gap in (m.chunk, 25):
            r = measure(m, images, actions, layout, dev, gap, a.count)
            print(
                f.parent.name,
                gap,
                *[
                    np.round(r[reason]["r2"], 3)
                    for reason in ("from_rest", "with_history", "repeated_goal_with_history", "odd")
                ],
                flush=True,
            )
            out["results"].append(r)
        save_json(f.parent / ("inverse_" + f.stem + ".json"), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--cache", type=Path, default=Path("/dev/shm/omni_v12_cube"))
    p.add_argument("--index", type=Path, default=Path("results/multimodal/omni_v12/cube/index.json"))
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
