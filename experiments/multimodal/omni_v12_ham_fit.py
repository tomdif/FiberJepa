"""Horizon comparison. Exclude every source episode in the HamJEPA test panels.
The filtered training cache never includes records from excluded episodes.
Both the image calibration and the forecasters are refitted on the remainder.
"""

import argparse
import subprocess
from pathlib import Path
from unittest.mock import patch

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

from . import omni_v12_impulse as impulse
from . import omni_v12_orbit as orbit
from . import omni_v12_polar as polar
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read, stamp
from .omni_v12_egress_confirm import sources
from .omni_v12_invariant import CACHE, DATA

UP = Path("scratch/v12_ham_ref")
H5 = Path("/root/jepa-lab/data/pusht_expert_train.h5")
NEW = ROOT / "ham_v1"
STATES = NEW / "moments.npz"
SEEDS = (3072, 7, 11)


def split():
    rev = subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip()
    assert rev == "fd4f7de927daa7831a6d51e95e0959a813c13901"
    subprocess.run(["git", "-C", str(UP), "diff", "--quiet", "HEAD", "--", "."], check=True)
    info = read(DATA / "index.json")
    with h5py.File(H5, "r") as db:
        ep = db["episode_idx"][:].reshape(-1).astype(np.int64)
        step = db["step_idx"][:].reshape(-1).astype(np.int64)
        n = db["ep_len"][:].reshape(-1).astype(np.int64)
        # Faster equivalent of max(step[ep==id])+1 used in eval.py.
        assert np.array_equal(np.unique(ep), np.arange(len(n)))
        maxima = np.full(len(n), -1)
        np.maximum.at(maxima, ep, step)
        assert np.array_equal(maxima + 1, n)
        assert np.array_equal(n[info["splits"]["train"]], info["lengths"])
    blocked = set()
    panels = {}
    for h in (25, 50, 75):
        valid = np.flatnonzero(step <= n[ep] - h - 1)
        chosen = np.sort(valid[np.random.default_rng(42).choice(len(valid) - 1, size=200, replace=False)])
        assert np.all(ep[chosen + h] == ep[chosen]) and np.all(step[chosen + h] == step[chosen] + h)
        blocked.update(ep[chosen].tolist())
        panels[str(h)] = [dict(row=int(j), episode=int(ep[j]), start=int(step[j])) for j in chosen]
    train = info["splits"]["train"]
    allowed = [i for i, x in enumerate(train) if x not in blocked]
    clean = [train[i] for i in allowed]
    assert len(clean) == 4287 and set(clean).isdisjoint(blocked)
    spec = dict(
        revision=rev,
        eval=file_digest(UP / "eval.py"),
        yaml=file_digest(UP / "config/eval/pusht.yaml"),
        code=file_digest(Path(__file__)),
        base=file_digest(DATA / "index.json"),
        panels=panels,
        train=clean,
        excluded=sorted(blocked),
        seeds=list(SEEDS),
        dependencies=sources(),
    )
    return spec, np.array(allowed)


def calibration(path, allowed):
    # Measure the 3-step effect of commands over 1,024 demonstration pairs.
    info = read(DATA / "index.json")
    rgb = np.load(CACHE / "rgb.npy", "r")
    actions = np.load(CACHE / "actions.npy", "r")
    assert read(CACHE / "progress.json") == dict(
        processed=len(info["splits"]["train"]), split=file_digest(DATA / "index.json")
    )
    n = np.array(info["lengths"])
    start = n.cumsum() - n
    rng = np.random.default_rng(7175)
    ids = rng.choice(allowed, 1024, replace=False)
    t = start[ids] + rng.integers(0, n[ids] - 4)
    images = torch.from_numpy(rgb[np.stack([t, t + 3], 1)]).cuda().float()
    u = torch.from_numpy(np.stack([actions[t + j] for j in range(3)], 1).sum(1)).cuda()
    xy = (
        torch.stack(torch.meshgrid(torch.arange(112), torch.arange(112), indexing="xy"), -1)
        .cuda()
        .reshape(-1, 2)
        .float()
    )
    candidates = []
    for angle in np.arange(16) * np.pi / 8.0:
        w = np.cos(angle) * np.array([1.0, -1.0, 0.0]) / np.sqrt(2) + np.sin(angle) * np.array(
            [1.0, 1.0, -2.0]
        ) / np.sqrt(6)
        value = images.reshape(2048, -1, 3) @ torch.tensor(w, device="cuda", dtype=torch.float32)
        for threshold in [16, 32, 48, 64, 88, 112]:
            mask = (value > threshold).float()
            size = mask.sum(1)
            center = (mask @ xy) / size.clamp_min(1)[:, None]
            motion = center[1::2] - center[::2]

            def corr(v, y):
                v = v - v.mean(0)
                y = y - y.mean(0)
                return float(((v * y).sum(0) / (v.norm(dim=0) * y.norm(dim=0) + 1.0e-7)).mean())

            if float((size >= 4).float().mean()) < 0.996 or float(size.mean()) > 600:
                continue
            candidates.append(
                dict(
                    w=w.tolist(),
                    threshold=threshold,
                    fit=corr(motion[:800], u[:800]),
                    check=corr(motion[800:], u[800:]),
                    median_pixels=float(size.median()),
                )
            )
    best = max(candidates, key=lambda q: q["fit"])
    # Average background from the replay, independent of any goal.
    bg = images[:64, 0].flatten(0, 2).median(0).values.tolist()
    result = dict(
        **best, background=bg, source=file_digest(Path(__file__)), split=file_digest(NEW / "clean.json")
    )
    if path.exists() and read(path) != result:
        raise ValueError("Different mask")
    save_json(path, result)
    return result


def prepare():
    NEW.mkdir(parents=True, exist_ok=True)
    spec, ids = split()
    path = NEW / "clean.json"
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    if (NEW / "moments.json").exists():
        assert file_digest(STATES) == read(NEW / "moments.json")["sha256"]
        return
    color = calibration(NEW / "motor_color.json", ids)
    print(stamp(), "clean", len(ids), "color", color, flush=True)
    n = np.array(read(DATA / "index.json")["lengths"])
    origin = n.cumsum() - n
    use = np.concatenate([np.arange(origin[i], origin[i] + n[i]) for i in ids])
    rgb = np.load(CACHE / "rgb.npy", "r")
    actions = np.load(CACHE / "actions.npy", "r")
    enc = polar.Harmonics(color, "cuda")
    x = []
    for j in range(0, len(use), 512):
        x.append(enc(torch.from_numpy(rgb[use[j : j + 512]]).cuda()).cpu().numpy())
    z = np.concatenate(x)
    np.savez(STATES, z=z, actions=actions[use], lengths=n[ids])
    record = dict(
        encoder=file_digest(Path(polar.__file__)),
        split=file_digest(path),
        motor=file_digest(NEW / "motor_color.json"),
        frames=len(z),
    )
    save_json(NEW / "moments.json", dict(spec=record, sha256=file_digest(STATES)))
    print(stamp(), record)


def fit(seed, part):
    assert read(NEW / "clean.json") == split()[0]
    # Redirect the same routines to the clean replay and empty output paths.
    with (
        patch.object(orbit, "POLAR", NEW),
        patch.object(orbit, "STATES", STATES),
        patch.object(impulse, "ROOT", NEW / "impulse_v1"),
        patch.object(impulse, "STATES", STATES),
    ):
        if part == "inverse":
            orbit.train(
                argparse.Namespace(
                    name=f"full_s{seed}", seed=seed, steps=8500, batch=768, far=75, include=0.55, predict=0.65
                )
            )
        else:
            impulse.fit(argparse.Namespace(seed=seed, steps=14000, batch=1536))
    print(stamp(), "trained", part, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--part", choices=["prepare", "inverse", "dynamics"], default="prepare")
    args = p.parse_args()
    if args.part == "prepare":
        prepare()
    else:
        fit(args.seed, args.part)
