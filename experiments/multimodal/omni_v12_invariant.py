"""Learn an appearance direction with high immediate action response.

An image-action covariance probe picks a chromatic half-space whose spatial
center follows executed commands. Suppress this component in the desired view
only. The policy sees the entire current frame. Long hindsight windows are
optional. No pose or segmentation annotations, reward or simulator queries.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_control as control
from . import omni_v12_evaluate as evaluation
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read

DATA = ROOT / "pusht"
CACHE = Path("/dev/shm/omni_v12_pusht")


def fit(path):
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
    ids = rng.choice(len(n), 1024, replace=False)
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
        **best, background=bg, source=file_digest(Path(__file__)), split=file_digest(DATA / "index.json")
    )
    if path.exists() and read(path) != result:
        raise ValueError("Different mask")
    save_json(path, result)
    print(result, flush=True)


def world(im, spec):
    x = im.float()
    w = torch.as_tensor(spec["w"], device=x.device, dtype=torch.float32)
    m = (x @ w > spec["threshold"]).float()
    expand = F.max_pool2d(m[:, None], 5, 1, 2)[:, 0] > 0
    return torch.where(expand[..., None], torch.tensor(spec["background"], device=x.device), x).to(im.dtype)


def far(cache, rng, model, n, dev, goal_max, history_drop, arrival=0.0, layout=None):
    """Longer offsets sampled within episodes without length bias."""
    img, acts = cache
    offsets, lengths = layout
    ids = rng.integers(len(lengths), size=n)
    max_gap = np.minimum(75, lengths[ids] - 1)
    gap = rng.integers(6, max_gap + 1)
    gap[rng.random(n) < 0.40] = 25
    starts = rng.integers(0, lengths[ids] - gap)
    t = offsets[ids] + starts
    rgb = img[np.stack((t, t + 6, t + gap), 1)]
    ticks = starts[:, None] + np.arange(-3, 0)
    prev = acts[offsets[ids, None] + ticks.clip(0)].copy()
    prev[ticks < 0] = 0.0
    prev[rng.random(n) < history_drop] = 0.0
    y = acts[t[:, None] + np.arange(6)]
    return tuple(
        torch.from_numpy(np.ascontiguousarray(z)).to(dev, non_blocking=True) for z in (rgb, prev, y, y.copy())
    )


def train(a):
    spec = read(a.mask)
    assert spec["source"] == file_digest(Path(__file__)) and spec["split"] == file_digest(DATA / "index.json")
    original = control.batch if a.mode == "near" else far

    def masked(*args, **kwargs):
        x, h, y, d = original(*args, **kwargs)
        x[:, 2] = world(x[:, 2], spec)
        return x, h, y, d

    cfg = argparse.Namespace(
        cache=CACHE,
        index=DATA / "index.json",
        out=DATA / a.name,
        device="cuda",
        seed=a.seed,
        visual="spatial",
        chunk=6,
        gap=30,
        drop=0.5,
        lr=0.0007,
        noise=0.03,
        forward=0.25,
        local=0.35,
        steps=5000,
        interval=1000,
        batch=128,
        arrival=0.0,
        cumulative=0.0,
        mode=a.mode,
        mask_hash=file_digest(a.mask),
        trainer=file_digest(Path(__file__)),
    )
    with patch.object(control, "batch", masked):
        control.train(cfg)


class WorldOnly(evaluation.VisualAgent):
    def __init__(self, *args, spec=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.spec = spec if spec is not None else read(DATA / "motor_color.json")

    @torch.inference_mode()
    def reset(self, goal):
        import cv2

        im = cv2.resize(goal, (112, 112), interpolation=cv2.INTER_AREA)
        self.goal = self.model.encoder(world(torch.from_numpy(im)[None].to(self.device), self.spec))
        self.prev = np.zeros((self.model.history, self.model.axes), np.float32)
        self.old = None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["fit", "near", "far", "evaluate"], required=True)
    p.add_argument("--mask", type=Path, default=DATA / "motor_color.json")
    p.add_argument("--name", default="invariant_s0")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.mode == "fit":
        fit(a.mask)
    elif a.mode == "evaluate":
        cfg = evaluation.parser().parse_args(
            [
                "--model",
                str(DATA / a.name / "model_5000.pt"),
                "--index",
                str(DATA / "index.json"),
                "--out",
                str(DATA / "metrics" / (a.name + "_5000_c3")),
                "--count",
                "96",
            ]
        )
        assert a.mask == DATA / "motor_color.json"
        evaluation.evaluate(cfg, WorldOnly)
    else:
        train(a)
