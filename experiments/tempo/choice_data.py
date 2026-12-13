"""Pair alternative plans for a controller that repeatedly revises its decisions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import read, require, sha
from fiber.contour.controller import checkpoint_model
from fiber.pro.model import initial, next_state
from fiber.pro.search import error

from .survivors import CHANNELS, LATENT, STAGES, TIMES, context, describe
from .tournament import (
    BATCH,
    CHOICES,
    FILES,
    FOLDER,
    GROUPS,
    LANES,
    REPEATS,
    STEPS,
    TRAIN,
    H,
    settings,
    verify,
)

CHUNK = 2


def index(folder=FOLDER, groups=GROUPS):
    header = read(folder / "settings.json")
    require(header == settings(), "Collection or forecast model changed")
    if groups == GROUPS:
        manifest = read(folder / "practice.json")
        require(len(manifest) == groups, "Missing groups")
        for j, row in enumerate(manifest):
            require(row["index"] == j and row["train"] == (j < TRAIN), "Training split")
            require(row["digest"] == sha(folder / f"set{j:04d}.npz"), "Digest")
        return sha(folder / "practice.json")
    require(0 < groups <= TRAIN and groups % CHUNK == 0, "Use training files only for short checks")
    return "preview"


def joined(folder, start, device, count=CHUNK):
    records = []
    for j in range(start, start + count):
        with np.load(folder / f"set{j:04d}.npz", allow_pickle=False) as z:
            item = dict(z)
            verify(item)
            records.append(item)

    def tensor(k):
        return torch.as_tensor(
            np.concatenate([r[k] for r in records]), device=device, dtype=torch.float32
        )

    state = initial(tensor("code"))
    action = tensor("action")
    state[:, 1:] = next_state(state[:, :-1], state[:, 1:, :6], action)
    state[:, 2:, 8:10] = action[:, :-1]
    return state, tensor("goal"), tensor("boxes"), action, tensor("proposal")


def arrival(x, g):
    """Approximate entry from images. Check the next image where available.

    This target is not a ten-frame benchmark score. The last bucket means
    that a settled entry was not observed during recording.
    """
    d, a = error(x, g[:, None])
    near = (d <= 8.25) & (a < 0.33)
    relaxed = (d <= 8.65) & (a < 0.345)
    stable = near.clone()
    stable[:, :-1] &= relaxed[:, 1:]
    t = torch.arange(x.shape[1], device=x.device)
    first = torch.where(stable & (t > 0), t, x.shape[1]).amin(-1)
    eligible = (first[:, None] > t[:CHOICES]) & ~near[:, :CHOICES]
    return first, eligible


def grouped(z):
    """Keep all eight attempts on an identical reset next to one another."""
    return z.unflatten(0, (-1, REPEATS)).transpose(1, 2).flatten(0, 1)


def features(net, x, g, b, plans):
    n = len(x)
    t = torch.arange(CHOICES, device=x.device)
    start = x[:, :CHOICES]
    box = b[:, None].expand(-1, CHOICES, -1)
    goal = g[:, None].expand(-1, CHOICES, -1)
    # The replay input is the selected plan before applying any motion.
    # The chosen actions were stored in float16. All calculations here
    # use float32. Geometry comes from the image of the requested goal.
    raw = torch.cat((start, box), -1).flatten(0, 1)
    y = net.rollout(raw, plans.flatten(0, 1)).view(n, CHOICES, H, -1)
    z = context(start, goal, box, CHOICES - t)
    channels = describe(start, goal, box, y.unsqueeze(2), CHOICES - t)
    return torch.cat((z, channels.flatten(2)), -1)


def target(net, x, b):
    y = torch.cat((x, b[:, None].expand(-1, len(x[0]), -1)), -1)
    c = net.code(y)
    return torch.cat([c[:, k : k + CHOICES] for k in TIMES], dim=-1)


class Cached:
    """Replay the frozen predictor once per training example, outside optimization."""

    def __init__(self, device, groups):
        self.net = checkpoint_model(Path("models") / FILES[0], device)
        self.graph = None
        if device == "cuda" and groups >= 8:
            n = CHUNK * BATCH
            self.sample = [
                torch.zeros(n, STEPS + 1, 15, device=device),
                torch.zeros(n, 6, device=device),
                torch.zeros(n, 8, device=device),
                torch.zeros(n, CHOICES, H, 2, device=device),
            ]
            self.sample[0][..., 4] = 1.0
            self.sample[1][..., 4] = 1.0
            self.sample[2][:] = torch.tensor([0, -9, 24, 6, 0, 12, 6, 18], device=device)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.encode(*self.sample)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.result = self.encode(*self.sample)

    def encode(self, x, g, b, path):
        z = features(self.net, x, g, b, path)
        truth = target(self.net, x, b)
        first, legal = arrival(x, g)
        row = torch.cat(
            (z, truth, first[:, None, None].expand(-1, CHOICES, 1), legal[..., None]), -1
        )
        return grouped(row).half()

    def __call__(self, x, g, b, u, path):
        if self.graph is None:
            return self.encode(x, g, b, path)
        for a, v in zip(self.sample, (x, g, b, path), strict=True):
            a.copy_(v)
        self.graph.replay()
        return self.result


@torch.no_grad()
def dataset(folder=FOLDER, device="cuda", groups=GROUPS, train=TRAIN):
    require(0 < train < groups and train % CHUNK == 0, "Partition")
    require((groups, train) == (GROUPS, TRAIN) or groups <= TRAIN, "Reserve validation groups")
    digest = index(folder, groups)
    encode = Cached(device, groups)
    out = None
    for j in range(0, groups, CHUNK):
        record = encode(*joined(folder, j, device))
        if out is None:
            out = record.new_empty(groups * LANES * CHOICES, REPEATS, record.shape[-1])
        out[j * LANES * CHOICES : (j + CHUNK) * LANES * CHOICES].copy_(record)
        if (j + CHUNK) % 128 == 0:
            print("encoded", j + CHUNK, flush=True)
    cut = train * LANES * CHOICES
    # Use training data only for per-coordinate target scales.
    width = LATENT * STAGES
    aligned = out[:cut, :, -(width + 2) : -2]
    mu = aligned.mean(dim=(0, 1), dtype=torch.float32)
    sq = aligned.square().mean(dim=(0, 1), dtype=torch.float32)
    std = (sq - mu.square()).clamp_min(0.015**2).sqrt()
    for batch in out.split(4096):
        require(torch.isfinite(batch).all(), "Nonfinite plan features")
        y = batch[..., -(width + 2) : -2]
        y.copy_((y.float() - mu) / std)
    return out[:cut], out[cut:], dict(index=digest, mean=mu.cpu(), scale=std.cpu())


def unpack(batch):
    """Training inputs end before all future and outcome fields."""
    a = batch.float()
    k = STAGES * LATENT + 2
    context = a[..., : -k - H * CHANNELS]
    proposals = a[..., -k - H * CHANNELS : -k].unflatten(-1, (H, CHANNELS))
    return context, proposals, a[..., -k:-2], a[..., -2].long(), a[..., -1]
