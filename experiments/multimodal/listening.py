"""Do synchronized microphones help early passive motion prediction?

A fixed set of five early origins is used for each demonstration. Episodes
are the statistical units. Camera, sensing time and prediction target stay
fixed while we silence, exchange or reduce the audio channels.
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

TIMES = (2, 4, 6, 8, 10)
MODES = ("full", "silent", "level_only", "exchanged", "no_camera", "proprio", "still", "velocity")


def early(ds):
    episode = ds.data["episode"].cpu().numpy()
    step = ds.data["step"].cpu().numpy()
    valid = ds.rows.cpu().numpy()
    rows = valid[np.isin(step[valid], TIMES)]
    groups, counts = np.unique(episode[rows], return_counts=True)
    ensure(
        len(groups) == len(np.unique(episode))
        and (counts == len(TIMES)).all()
        and np.array_equal(step[rows], np.tile(TIMES, len(groups))),
        "Insufficient early observations",
    )
    alternate = np.arange(len(groups))
    for source in np.unique(groups // 1000):
        ix = np.flatnonzero(groups // 1000 == source)
        ensure(len(ix) > 1, "A different recording is required")
        alternate[ix] = np.roll(ix, 1)
    other = rows.reshape(len(groups), -1)[alternate].reshape(-1)
    ensure(
        (episode[rows] != episode[other]).all() and np.array_equal(step[rows], step[other]),
        "Exchange",
    )
    return rows, other


def metrics(data):
    r = {}
    for k in MODES:
        error = data[k].astype(np.float64)
        target = data["movement"].astype(np.float64)
        cm = np.linalg.norm(error, axis=-1)
        lateral = target[:, 1]
        side = np.abs(lateral) >= 2.0
        predicted = error[:, 1] + lateral
        value = predicted * lateral
        correct = (value > 0) + 0.5 * (value == 0)
        r[k] = dict(
            cm=float(cm.mean()),
            by_time=cm.reshape(-1, len(TIMES)).mean(0).tolist(),
            lateral=int(side.sum()),
            side_agreement=float(correct[side].mean()) if side.any() else None,
        )
    return r


@torch.inference_mode()
def evaluate(model, ds):
    rows, exchange = early(ds)
    keys = torch.as_tensor(rows, device=ds.device)
    other = torch.as_tensor(exchange, device=ds.device)
    w = ds.window(keys)
    sound = w.history["audio"]
    source = ds.window(other).history["audio"]
    only_level = Signal(sound.values[..., 0], sound.present, sound.times)
    state = w.history["state"]
    goal = w.future["state"][:, -1, :3]
    now = state.values[:, -1, :3]
    gain = goal.new_tensor(ds.stats["state"][1][:3]) * 100.0
    measured = (goal - now) * gain

    def array(x):
        return x.cpu().numpy()

    logs = dict(
        row=rows,
        episode=array(ds.data["episode"][keys]),
        alternative=exchange,
        movement=array(measured),
    )
    rgb = w.history["rgb"]
    for mode in MODES:
        if mode == "still":
            forecast = now
        elif mode == "velocity":
            forecast = now + 4.0 * (now - state.values[:, 0, :3])
        else:
            context = {"state": state}
            if mode not in ("no_camera", "proprio"):
                context["rgb"] = rgb
            if mode not in ("silent", "proprio"):
                context["audio"] = {"exchanged": source, "level_only": only_level}.get(mode, sound)
            forecast = model(context, [("state", 8)]).values[:, 0, :3]
        logs[mode] = array((forecast - goal) * gain)
    return logs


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
    data = evaluate(pack.model, ds)
    dest = a.output / a.model.stem / (a.split + ".npz")
    store(dest, **data)
    report = dict(
        model=digest(a.model),
        source=ds.sha256,
        file=digest(dest),
        episodes=len(np.unique(data["episode"])),
        origins=list(TIMES),
        horizon=8,
        split=a.split,
        metrics=metrics(data),
    )
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("centimeters", {k: round(v["cm"], 4) for k, v in report["metrics"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--root", type=Path, default=streams.DEFAULT)
    p.add_argument("--output", type=Path, default=Path("results/multimodal/listening"))
    p.add_argument("--repacked", action="store_true")
    run(p.parse_args())
