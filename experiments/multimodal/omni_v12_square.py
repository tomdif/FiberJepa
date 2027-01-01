"""Transport image pairs, histories and planned actions together under square symmetries."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import omni_v12_control as control
from . import omni_v12_evaluate as evaluation
from .omni_v12_cache import file_digest


def transforms(x):
    """Eight square isometries acting on the final two spatial dimensions."""
    return torch.stack([torch.rot90(im, i, (-2, -1)) for im in (x, x.flip(-1)) for i in range(4)])


def matrices(device):
    # Row vectors (x,y), with image y increasing downwards.
    turn = torch.tensor([[0.0, -1.0], [1.0, 0.0]], device=device)
    mirror = torch.diag(torch.tensor([-1.0, 1.0], device=device))
    return torch.stack(
        [
            first @ torch.linalg.matrix_power(turn, i)
            for first in (torch.eye(2, device=device), mirror)
            for i in range(4)
        ]
    )


def warp(rgb, group, permutation):
    n, t, h, w, c = rgb.shape
    grid = rgb.view(n, t, h * w, c)
    ids = permutation[group][:, None, :, None].expand(n, t, h * w, c)
    return grid.gather(2, ids).reshape_as(rgb)


def permute(side, device):
    return transforms(torch.arange(side * side, device=device).view(side, side)).reshape(8, -1)


def train(a):
    original = control.batch
    idx = permute(112, a.device)
    basis = matrices(a.device)

    def rotated(*args, **kwargs):
        x, h, y, d = original(*args, **kwargs)
        group = torch.randint(8, (len(x),), device=x.device)
        rot = basis[group]
        return warp(x, group, idx), h @ rot, y @ rot, d @ rot

    with patch.object(control, "batch", rotated):
        control.train(a)


class Square(evaluation.VisualAgent):
    reduce = "average"

    def encode(self, im):
        import cv2

        tile = torch.from_numpy(cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA)).to(self.device)
        views = transforms(tile.permute(2, 0, 1)).permute(0, 2, 3, 1).contiguous()
        return self.model.encoder(views)

    @torch.inference_mode()
    def decide(self, rgb):
        z = self.encode(rgb)
        basis = matrices(self.device)
        history = torch.from_numpy(self.prev).to(self.device)
        y = self.model.commands(z, self.goal, history @ basis) @ basis.transpose(1, 2)
        if self.reduce == "average":
            proposal = y.mean(0)
        else:
            prefix = y[:, : self.commit].cumsum(1).flatten(1)
            proposal = y[torch.cdist(prefix, prefix).sum(-1).argmin()]
        action = (proposal[: self.commit] * self.gain).clamp(-1.0, 1.0).cpu().numpy()
        if not np.isfinite(action).all():
            raise ValueError("Non-finite")
        self.prev = np.concatenate([self.prev, action])[-self.model.history :]
        return action


class Medoid(Square):
    reduce = "medoid"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/multimodal/omni_v12/pusht"))
    p.add_argument("--job", choices=["train", "average", "medoid"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="square_s0")
    a = p.parse_args()
    dest = a.root / a.model
    if a.job == "train":
        train(
            argparse.Namespace(
                cache=Path("/dev/shm/omni_v12_pusht"),
                index=a.root / "index.json",
                out=dest,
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
                square=file_digest(Path(__file__)),
            )
        )
    else:
        out = a.root / "metrics" / f"{a.job}_{a.model}_5000_c3"
        args = evaluation.parser().parse_args(
            [
                "--model",
                str(dest / "model_5000.pt"),
                "--index",
                str(a.root / "index.json"),
                "--out",
                str(out),
                "--count",
                "96",
            ]
        )
        evaluation.evaluate(args, Square if a.job == "average" else Medoid)
