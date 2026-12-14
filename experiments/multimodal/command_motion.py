"""Materialize frozen state and command embeddings on the executed timing edits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa import Predictor, Signal
from fiberjepa.steering import CHECKPOINT, Edit, timed_commands

from .download import digest
from .modifier_data import ROOT as SOURCE
from .modifier_data import WEIGHTS
from .robot_data import ensure

ROOT = Path("results/multimodal/command_shape")


def by_distance(positions):
    """Twenty intervals along the arc. Ignore rest, preserve turns and spatial units."""
    xy = np.asarray(positions, dtype=np.float64)
    size = xy.shape
    ensure(size[-2:] == (21, 2) and np.isfinite(xy).all(), "Expected planar positions")
    out = []
    for x in xy.reshape(-1, 21, 2):
        d = np.linalg.norm(np.diff(x, axis=0), axis=-1)
        valid = np.r_[True, d > 0]
        s = np.r_[0, d.cumsum()][valid]
        ensure(len(s) > 1, "Stationary replay")
        t = np.linspace(0, s[-1], 21)
        out.append(np.column_stack([np.interp(t, s, c) for c in x[valid].T]))
    return np.stack(out).reshape(size).astype(np.float32)


def histories(xy, ids):
    bank = np.zeros((8, 6, 20, 2), np.float32)
    for i, k in np.ndindex(8, 6):
        u = timed_commands(i, Edit.decode(k))
        bank[i, k, : len(u)] = u
    action = bank[ids]
    points = np.zeros_like(xy)
    points[..., 1:, :] = action.cumsum(-2)
    return dict(
        state=xy,
        action=action,
        state_arc=by_distance(xy),
        action_arc=np.diff(by_distance(points), axis=-2),
    )


@torch.inference_mode()
def encode(p, key, x, batch=128):
    name = key.split("_")[0]
    z = torch.from_numpy(x.reshape(-1, *x.shape[-2:])).to(p.device)
    if name == "state":
        z = p.calibration["tworoom"].normalize(name, z)
    features = []
    for r in z.split(batch):
        m = p.model.observe({name: Signal(r)})
        features.append(
            torch.cat((m.slots.mean(1), p.model.encoder.embed(m)), dim=-1).cpu().numpy()
        )
    return np.concatenate(features).reshape(*x.shape[:-2], -1)


def run(split):
    torch.set_num_threads(2)
    p = Predictor.from_checkpoint(WEIGHTS, sha256=CHECKPOINT)
    path = SOURCE / split / "rooms.npz"
    ensure(
        digest(path) == json.loads(path.with_suffix(".json").read_text())["file"], "Wrong replay"
    )
    with np.load(path, allow_pickle=False) as d:
        xy = d["xy"][:, 0]
        ids = d["routes"][:, 0]
    ROOT.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, x in histories(xy, ids).items():
        result[name] = encode(p, name, x)
        ensure(np.isfinite(result[name]).all(), "Nonfinite output")
        print(name, result[name].shape, flush=True)
    target = ROOT / (split + ".npz")
    np.savez_compressed(target, **result)
    target.with_suffix(".json").write_text(
        json.dumps(
            dict(
                split=split,
                model=CHECKPOINT,
                inputs=digest(path),
                file=digest(target),
                torch=str(torch.__version__),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    run(parser.parse_args().split)
