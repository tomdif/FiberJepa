"""Distinguish alternative motor programs at a fixed visual starting point.

A predictor is rewarded only for assigning the true action sequence to the
change seen in the images. Holding the initial embedding fixed across negatives
prevents earning credit by recognizing which scene a future came from. The
auxiliary module is discarded after training.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_control import mlp
from .omni_v12_path import train


def alternatives(actions, kind):
    # Equal distribution of the candidates, except in the explicit signed
    # intervention arm which also asks about the opposite direction.
    other = [actions.roll(k, 0) for k in (1, 3, 5, 7, 11, 13)]
    if kind == "signed":
        other[-1] = -actions
    elif kind != "swap":
        raise ValueError(kind)
    return torch.stack([actions, *other], 1)


class Effect(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.before = nn.Sequential(nn.Linear(256, 64), nn.LayerNorm(64))
        self.transition = mlp(64 + 6 * d, 48, 192)
        self.visual = mlp(256, 48, 192)

    def loss(self, codes, path, gap, kind):
        z, nxt, _ = codes.reshape(len(path), 3, -1).unbind(1)
        y = self.visual(nxt - z)
        u = alternatives(path[:, :6].flatten(1), kind)
        x = self.before(z)[:, None].expand(-1, u.shape[1], -1)
        hypotheses = self.transition(torch.cat([x, 4 * u], -1))
        with torch.autocast(device_type=z.device.type, enabled=False):
            predicted = F.normalize(hypotheses.float(), dim=-1)
            observed = F.normalize(y.float(), dim=-1)
            match = (predicted * observed[:, None]).sum(-1) / 0.09
            return F.cross_entropy(match, torch.zeros(len(path), device=z.device, dtype=torch.long))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, default=Path("results/multimodal/omni_v12/pusht/index.json"))
    p.add_argument("--cache", type=Path, default=Path("/dev/shm/omni_v12_pusht"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kind", choices=["swap", "signed"], required=True)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weight", type=float, default=0.07)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="cuda")
    train(p.parse_args(), readout=Effect, source=Path(__file__))
