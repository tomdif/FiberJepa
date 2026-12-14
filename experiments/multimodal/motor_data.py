"""Build local training caches for the motor extension. Observations and supervision have separate paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from fiber.multimodal import Signal, load_checkpoint
from fiberjepa.motor import PAST, Observation, strip

from . import streams, train
from .download import digest
from .robot_data import ensure, valid_rows

NAME = "fiber13_s0"
FILE = Path("models/multimodal") / (NAME + ".pt")
PARENT = "75ad8ba11c7f68990e75f2a7db3aced71c9e47cb0161af004c2ec2320c45949b"
SOURCES = ("pusht", "tworoom", "reacher", "cube", "libero", "cria", "shear")
H = 8
CACHE = Path("scratch/motor")
SIZES = {"train": 65536, "dev": 2048, "test": 4096, "new_surface": 4096, "novel_contact": 4096}
SEED = 785143


class Examples(NamedTuple):
    obs: Observation
    plan: Tensor
    change: Tensor
    target: Tensor
    reference: Tensor
    episode: Tensor
    row: Tensor
    camera: Tensor


def select(g: Examples, index):
    return Examples(Observation(*(a[index] for a in g.obs)), *(a[index] for a in g[1:]))


def cat(items):
    return Examples(
        Observation(*(torch.cat(col) for col in zip(*(g.obs for g in items), strict=True))),
        *(torch.cat(col) for col in zip(*(g[1:] for g in items), strict=True)),
    )


def collection(name, split, calibration):
    path = streams.DEFAULT / name / (split + ".npz")
    fixed = json.loads((streams.DATA / name / "index.json").read_text())[split]
    ensure(digest(path) == fixed["sha256"], "Wrong input")
    keep = ("state", "action", "touch", "step", "episode", "rgb")
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in keep if k in data}
    if split == "train":
        ensure(streams.moments(arrays) == calibration.stats, "Invalid calibration")
    rows = valid_rows(arrays["episode"], arrays["step"], H, PAST)
    ensure(len(rows) == fixed["windows"], "Trajectory break")
    arrays = streams.normalize(arrays, calibration.stats)
    return arrays, rows, fixed["sha256"]


def features(model, state, seen, touch, prev, plan, frame=None, available=None, *, reference=True):
    """All features come from the latest reading and previous commands."""
    mask = seen.bool()
    state = state.masked_fill(~mask, 0)
    signals = {
        "state": Signal(state[:, None], channels=mask[:, None]),
        "action": Signal(prev, times=state.new_tensor([-2, -1])),
    }
    if touch is not None:
        signals["touch"] = Signal.now(touch)
    if frame is not None:
        signals["rgb"] = Signal.now(frame, available)
    memory = model.observe(signals, check=False)
    z = model.encoder.embed(memory)
    col = strip(state)
    raw = torch.zeros_like(col)
    if reference:
        y = model.predict(memory, [("state", H)], plan, check=False)
        raw = y.values[:, 0] - col
    force = torch.zeros_like(col) if touch is None else strip(touch)
    measured = (
        torch.zeros_like(col, dtype=torch.bool)
        if touch is None
        else strip(torch.ones_like(touch)).bool()
    )
    active = strip(torch.ones_like(plan[:, 0])).bool()
    return Observation(
        col, strip(mask.float()).bool(), force, measured, strip(prev), active, z
    ), raw


@torch.inference_mode()
def batch(net, d, idx, seen, camera, device):
    past = idx[:, None] + np.arange(-PAST, 0)
    future = idx[:, None] + np.arange(1, H + 1)

    def x(key, ix):
        return torch.as_tensor(d[key][ix], device=device)

    prev = x("action", past)
    plan = x("action", future - 1)
    state = x("state", idx)
    frame = x("rgb", idx) if "rgb" in d and camera.any() else None
    touch = x("touch", idx) if "touch" in d else None
    enabled = torch.as_tensor(camera, device=device)
    obs, raw = features(
        net, state, torch.as_tensor(seen, device=device), touch, prev, plan, frame, enabled
    )
    target = x("state", future)
    change = strip(target - state[:, None])
    key = net.target({"state": Signal.now(target[:, -1])}, check=False)
    return Examples(
        obs,
        strip(plan),
        change,
        key,
        raw,
        x("episode", idx).long(),
        torch.as_tensor(idx, device=device),
        enabled,
    )


def spec(name, split):
    return dict(
        parent=PARENT,
        code=digest(Path(__file__)),
        source=name,
        split=split,
        inputs=json.loads((streams.DATA / name / "index.json").read_text())[split]["sha256"],
        seed=SEED,
        count=SIZES[split],
    )


def path(name, split):
    return CACHE / split / (name + ".pt")


def load(name, split, device="cpu"):
    d = torch.load(path(name, split), map_location=device, weights_only=True)
    ensure(d["spec"] == spec(name, split), "Cache changed")
    return Examples(Observation(*d["features"]), *d["labels"])


def extract(b, name, split, device):
    out = path(name, split)
    if out.exists():
        load(name, split)
        print("verified", out, flush=True)
        return
    meta = spec(name, split)
    data, rows, sha = collection(name, split, b.calibration[name])
    ensure(sha == meta["inputs"], "Changed pack")
    rng = np.random.default_rng([SEED, SOURCES.index(name), list(SIZES).index(split)])
    n = SIZES[split]
    if n >= len(rows) and split != "train":
        idx = rows
    else:
        idx = np.sort(rng.choice(rows, n, replace=n > len(rows)))
    # During training, sometimes hide one scalar and the optional frame.
    seen = np.ones((len(idx), data["state"].shape[1]), bool)
    cam = np.zeros(len(idx), bool)
    if split == "train":
        hide = rng.random(len(idx)) < 0.35
        seen[hide, rng.integers(seen.shape[1], size=hide.sum())] = False
        if "rgb" in data:
            cam = rng.random(len(idx)) < 0.5
    records = []
    for i in range(0, len(idx), 512):
        a = slice(i, i + 512)
        records.append(batch(b.model, data, idx[a], seen[a], cam[a], device))
    v = cat(records)
    ensure(
        v.obs.visible.any(1).all() and all(torch.isfinite(x).all() for x in (*v.obs, *v[1:])),
        "Data error",
    )
    train.store(
        out,
        dict(
            spec=meta, features=tuple(x.cpu() for x in v.obs), labels=tuple(x.cpu() for x in v[1:])
        ),
    )
    print(name, split, len(idx), digest(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SIZES, nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--sources", choices=SOURCES, nargs="+", default=list(SOURCES))
    args = p.parse_args()
    train.setup(torch.device(args.device), SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bundle = load_checkpoint(FILE, device=args.device, sha256=PARENT)
    for sp in args.split:
        for name in args.sources:
            extract(bundle, name, sp, args.device)
