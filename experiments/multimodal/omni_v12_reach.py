"""Learn relative motor coordinates tied to gripper closure, using commands only.

An image before closure predicts the remaining summed translational commands.
Subtracting two estimates permits changing the object's location independently
of where the goal wrist is parked. The approach and the self-motion map share
the frozen Cube JEPA encoder. The signal is noisy because commands can saturate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA, atomic_save, mlp
from .omni_v12_steer import fit_map, reliability


def closure_rows(u):
    # Non-overlapping approach periods defined by the commands to the final
    # control channel. Low-pass and require both a quiet lead-in and a dwell.
    if u.ndim != 3 or u.shape[-1] != 5:
        raise ValueError("Expected 5-D action replay")
    g = u[:, :, 4]
    ma = np.lib.stride_tricks.sliding_window_view(g, 5, axis=1).mean(-1)
    candidates = (ma[:, :-6] < 0.10) & (ma[:, 6:] > 0.26)
    selected = []
    for ep in range(len(u)):
        last = -50
        for start in np.flatnonzero(candidates[ep]):
            close = int(start + 6)
            if close - last < 35 or close < 8:
                continue
            last = close
            # Avoid examples containing a previous carry during approach.
            begin = max(0, close - 30)
            held = np.flatnonzero(g[ep, begin : close - 4] > 0.30)
            if len(held):
                begin += int(held[-1]) + 1
            for t in range(begin, close, 2):
                selected.append([ep, t, close])
            if (close - begin) % 2 == 0:
                selected.append([ep, close - 1, close])
    if not selected:
        raise ValueError("No closure events")
    return np.asarray(selected, dtype=np.int64)


def load_model(path, dev):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    model = DirectJEPA(**ck["cfg"])
    model.load_state_dict(ck["state"])
    if model.axes != 5:
        raise ValueError("Cube only")
    return model.to(dev, memory_format=torch.channels_last).eval().requires_grad_(False), ck["meta"]


def train(a):
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(0.07)
    a.out.mkdir(exist_ok=True, parents=True)
    model, meta = load_model(a.model, dev)
    if (a.out / "approach.pt").exists():
        raise ValueError("Existing run")
    if meta["index_sha256"] != file_digest(a.index) or json.loads(
        (a.cache / "progress.json").read_text()
    ) != {"processed": 4400, "split": file_digest(a.index)}:
        raise RuntimeError("Wrong replay")
    rgb = np.load(a.cache / "rgb.npy", "r")
    u = np.load(a.cache / "actions.npy", "r")
    rows = closure_rows(u)
    ep, t, close = rows.T
    print("Approach examples", len(ep), "unique trajectories", len(np.unique(ep)), flush=True)
    total = np.pad(u[:, :, :3].cumsum(1), ((0, 0), (1, 0), (0, 0)))
    desired = total[ep, close] - total[ep, t]
    # A common lookup table lets us pair any two in-episode instants without
    # recomputing the visual codes for each servo calibration target.
    flat, lookup = np.unique(np.r_[ep * 201 + t, ep * 201 + np.minimum(t + 3, close)], return_inverse=True)
    table = []
    for step in range(0, len(flat), 256):
        imgs = rgb.reshape(-1, 112, 112, 3)[flat[step : step + 256]]
        table.append(model.encoder(torch.from_numpy(imgs).to(dev)))
    table = torch.cat(table)
    z, near = table[torch.as_tensor(lookup, device=dev)].chunk(2)
    y = torch.from_numpy(desired).to(dev)
    increment = torch.from_numpy(total[ep, np.minimum(t + 3, close)] - total[ep, t]).to(dev)
    train = torch.tensor(ep < 4100, device=dev)
    check = ~train
    rows_fit = train.nonzero().flatten()
    odd = fit_map(z[train] - near[train], increment[train])
    print(
        "Predicting observed motion",
        reliability((z[check] - near[check]) @ odd, increment[check]).tolist(),
        flush=True,
    )
    # The separate calibration check does not drive model selection. The frozen
    # source encoder was trained on all 4,400 training episodes.
    readout = mlp(256, 3, 512).to(dev)
    opt = torch.optim.AdamW(readout.parameters(), lr=0.0015, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=0.00005)
    for step in range(a.steps):
        idx = rows_fit[torch.randint(len(rows_fit), (256,), device=dev)]
        guess = readout(z[idx])
        short = readout(near[idx])
        objective = F.smooth_l1_loss(guess, y[idx], beta=0.45) + 0.25 * F.smooth_l1_loss(
            guess - short, increment[idx], beta=0.30
        )
        opt.zero_grad()
        objective.backward()
        opt.step()
        sched.step()
        if (step + 1) % 1000 == 0:
            print("train", step + 1, float(objective.detach()), flush=True)
    with torch.no_grad():
        ref = y[check]
        pred = readout.eval()(z[check])
        stats = dict(
            r2=(1.0 - (ref - pred).square().mean(0) / ref.var(0)).tolist(),
            median_abs=(ref - pred).abs().median(0).values.tolist(),
            p90_abs=torch.quantile((ref - pred).abs(), 0.90, dim=0).tolist(),
            self_r2=reliability((z[check] - near[check]) @ odd, increment[check]).tolist(),
        )
    info = dict(
        model_sha=file_digest(a.model),
        index_sha=file_digest(a.index),
        source=file_digest(Path(__file__)),
        seed=a.seed,
        steps=a.steps,
        examples=len(ep),
        train_count=len(rows_fit),
        probe_count=int(check.sum()),
        probe=stats,
    )
    p = a.out / "approach.pt"
    # A positive difference in the direction of observed motion is required.
    atomic_save(p, dict(network=readout.state_dict(), motion=-odd, meta=info))
    save_json(a.out / "approach.json", dict(sha=file_digest(p), **info))
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    root = Path("results/multimodal/omni_v12/cube")
    p.add_argument("--index", type=Path, default=root / "index.json")
    p.add_argument("--model", type=Path, default=root / "coherence_s0/model_5000.pt")
    p.add_argument("--cache", type=Path, default=Path("/dev/shm/omni_v12_cube"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=4000)
    train(p.parse_args())
