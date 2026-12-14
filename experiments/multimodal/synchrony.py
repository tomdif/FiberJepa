"""Whole-episode microphone controls at every valid SoundAct forecast origin.

The full model sees causal history only. Two deliberately mismatched
recordings and a left/right exchange probe temporal and spatial dependence.
Do not interpret a mismatched recording as a deployable forecast.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import Signal, load_checkpoint

from . import streams
from .download import digest
from .robot_data import ensure, store
from .train import setup

MODES = (
    "full",
    "silent",
    "energy",
    "wrong_demo",
    "wrong_time",
    "reversed_mics",
    "no_camera",
    "proprio",
    "still",
    "velocity",
)


def substitution(episodes):
    """Use a different demonstration of the same task at similar relative progress.

    For the timing control, rotate within the same episode by half its length.
    Hold the availability of the current and previous audio buffers fixed.
    """
    groups = np.unique(episodes)
    by = {e: np.flatnonzero(episodes == e) for e in groups}
    other = np.empty(len(episodes), np.int64)
    rotated = np.empty_like(other)
    for task in np.unique(groups // 1000):
        keys = groups[groups // 1000 == task]
        ensure(len(keys) > 1, "Need at least two demonstrations per task")
        for e, alternate in zip(keys, np.roll(keys, 1), strict=True):
            idx = by[e]
            alt = by[alternate]
            ensure(min(len(idx), len(alt)) >= 6, "Recording too short")
            # Origins 0 and 1 have only one complete audio clip. At all
            # subsequent origins both audio clips must be available.
            other[idx[:2]] = alt[:2]
            other[idx[2:]] = alt[
                np.rint(np.linspace(2, len(alt) - 1, len(idx) - 2)).astype(np.int64)
            ]
            rotated[idx] = np.roll(idx, len(idx) // 2)
    ensure(
        (episodes[other] != episodes).all() and np.all(episodes[rotated] == episodes),
        "Substitution",
    )
    return other, rotated


def mirror(audio):
    """Exchange microphone features. Use energy, delay, band and level conventions from StereoFeatures."""
    plane = audio[..., 1]
    flipped = torch.cat(
        (
            plane[..., :41, :].flip(-2),
            255 - plane[..., 41:61, :],
            plane[..., 61:63, :].flip(-2),
            255 - plane[..., 63:64, :],
        ),
        -2,
    )
    return torch.stack((audio[..., 0], flipped), -1)


def substitute(ds, ids, regular):
    # Where a rotated origin lacks an earlier buffer, use a valid current buffer
    # in the same half. Presence itself is always copied from the primary row.
    times = ds.history[::2]
    first = ids + times[0]
    earlier = torch.where(ds.data["step"][first] >= 2, first, ids)
    values = ds.data["audio"][torch.stack((earlier, ids), 1)]
    return Signal(values, regular.present, regular.times)


@torch.inference_mode()
def evaluate(model, ds, batch):
    rows = ds.rows
    episode = ds.data["episode"][rows].cpu().numpy()
    other, rotated = substitution(episode)
    choices = torch.stack(
        (
            rows,
            rows[torch.as_tensor(other, device=ds.device)],
            rows[torch.as_tensor(rotated, device=ds.device)],
        ),
        1,
    )
    outputs = []
    for chunk in choices.split(batch):
        ids, alt, wrong = chunk.unbind(1)
        w = ds.window(ids)
        state = w.history["state"]
        visual = w.history["rgb"]
        mic = w.history["audio"]
        target = w.future["state"][:, -1, :3]
        gain = target.new_tensor(ds.stats["state"][1][:3]) * 100
        here = state.values[:, -1, :3]
        drift = here + 4 * (here - state.values[:, 0, :3])
        sounds = {
            "full": mic,
            "energy": Signal(mic.values[..., 0], mic.present, mic.times),
            "wrong_demo": substitute(ds, alt, mic),
            "wrong_time": substitute(ds, wrong, mic),
            "reversed_mics": Signal(mirror(mic.values), mic.present, mic.times),
            "no_camera": mic,
        }
        row = {}
        for mode in MODES:
            if mode == "still":
                pred = here
            elif mode == "velocity":
                pred = drift
            else:
                context = {"state": state}
                if mode not in ("no_camera", "proprio"):
                    context["rgb"] = visual
                if mode in sounds:
                    context["audio"] = sounds[mode]
                pred = model(context, [("state", 8)], check=False).values[:, 0, :3]
            row[mode] = ((pred - target) * gain).norm(dim=-1).cpu().numpy()
        outputs.append(row)
    scores = {k: np.concatenate([x[k] for x in outputs]) for k in MODES}
    scores.update(
        row=rows.cpu().numpy(),
        cluster=episode,
        exchange=choices[:, 1].cpu().numpy(),
        rotate=choices[:, 2].cpu().numpy(),
        step=ds.data["step"][rows].cpu().numpy(),
    )
    return scores


def means(data):
    episodes = data["cluster"]
    keys = np.unique(episodes)
    return {
        k: float(np.mean([data[k][episodes == ep].mean(dtype=np.float64) for ep in keys]))
        for k in MODES
    }


def run(a):
    setup(torch.device(a.device), 0)
    pack = load_checkpoint(a.model, device=a.device)
    ds = streams.load(
        "soundact",
        a.split,
        root=a.root,
        device=a.device,
        stats=pack.calibration["soundact"].stats,
        verify=not a.repacked,
    )
    data = evaluate(pack.model, ds, a.batch)
    file = a.output / a.model.stem / (a.split + ".npz")
    store(file, **data)
    record = dict(
        model=pack.info["sha256"],
        data=ds.sha256,
        sha256=digest(file),
        split=a.split,
        examples=len(data["row"]),
        episodes=len(np.unique(data["cluster"])),
        batch=a.batch,
        cm=means(data),
    )
    file.with_suffix(".json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print("mean cm per episode", {k: round(v, 4) for k, v in record["cm"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--output", type=Path, default=Path("results/multimodal/synchrony"))
    p.add_argument("--repacked", action="store_true")
    run(p.parse_args())
