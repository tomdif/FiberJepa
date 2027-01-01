"""Learn an action-conditioned response around a moving silhouette.

Recompute the swept clearance at each model step. A baseline carries the
passive velocity forward, then a neural correction predicts friction, impact
and turn. The current occupancy map is extracted from the first image.
No access to the physics parameters or simulator at inference.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_inertia_views as views
from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import atomic_save
from .omni_v12_cycle import read
from .omni_v12_impulse import plane
from .omni_v12_inertia_data import CACHE, OUT, SHARDS


def direction(x):
    return F.normalize(x, dim=-1, eps=0.001)


def read_map(grid, pos, R):
    # Transform the ray back to the orientation in which the silhouette
    # was observed. Express the outward normals in the live camera frame.
    coords = pos @ R
    n = len(pos)
    f = F.grid_sample(grid, coords[:, None] / 48, align_corners=True, padding_mode="border")[
        :, :, 0
    ].transpose(1, 2)
    unit = f[:, :, 1:3] @ R.transpose(1, 2)
    return torch.cat([f[:, :, 0:1].clamp(-20, 20) / 8.0, unit], 2)


class Kinetics(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("samples", torch.linspace(0, 1, 5)[None, :, None])
        self.register_buffer("unit", torch.tensor([[12.0, 12.0, 11.0, 11.0, 0.20]]))
        self.register_buffer("free", torch.tensor([12.85, 4.85]))
        self.net = nn.Sequential(
            nn.Linear(49, 192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
            nn.Linear(128, 5),
        )

    def forward(self, z, v, w, last, u, rg, grid):
        p = z[:, :2]
        x = z[:, 2:4]
        tip = p - x
        travel = self.free[0] * u + self.free[1] * last
        R = plane(torch.stack([z[:, 4].cos(), z[:, 4].sin()], 1))
        pos = tip[:, None] + self.samples * (travel - v[:, 2:4])[:, None]
        field = read_map(grid, pos, R)
        center = field[:, 2, 1:3]
        torque = (tip[:, 0] * center[:, 1] - tip[:, 1] * center[:, 0])[:, None] / 16.0
        wall = torch.cat([z[:, :4], 223 - z[:, :4]], 1).clamp(0, 40) / 40
        slip = travel - v[:, 2:4]
        contact = (slip * center).sum(1, keepdim=True) / 16
        h = torch.cat(
            [
                field.flatten(1),
                tip.clamp(-56, 56) / 28,
                direction(tip),
                wall,
                v / self.unit,
                w / self.unit,
                last,
                u,
                travel / 18,
                slip / 18,
                rg[:, None] / 16,
                torque,
                contact,
                field[:, :, 0].min(1, keepdim=True).values,
            ],
            1,
        )
        # Account for residual momentum even without a new collision.
        inertia = torch.cat([travel, v[:, 2:] * 0.85], 1)
        delta = inertia + self.unit * self.net(h)
        return delta


def training_data():
    parts = []
    refs = []
    for j in range(SHARDS):
        note = OUT / f"views_{j}.json"
        f = CACHE / f"views_{j}.npz"
        assert file_digest(f) == read(note)["archive"] and read(note)["source"] == file_digest(
            Path(views.__file__)
        )
        refs.append(file_digest(note))
        with np.load(f) as d:
            parts.append({k: d[k] for k in ["z", "maps", "rg", "a"]})
    z, grids, rg, a = [
        torch.from_numpy(np.concatenate([r[k] for r in parts])).cuda() for k in ["z", "maps", "rg", "a"]
    ]
    v = torch.diff(z, dim=1)
    clean = (
        (v[:, :, 2:4].norm(dim=-1) < 30)
        & (v[:, :, 4].abs() < 0.96)
        & ((z[:, 1:, :2] - 111.5).abs().amax(dim=-1) < 109)
    )
    i, t = clean.nonzero(as_tuple=True)
    v = F.pad(v, (0, 0, 2, 0))
    u = F.pad(a, (0, 0, 1, 0))
    return (z[i, t], v[i, t + 1], v[i, t], u[i, t], u[i, t + 1], rg[i], i, v[i, t + 2]), grids, refs


def train(s):
    torch.manual_seed(s)
    torch.set_float32_matmul_precision("high")
    values, grids, refs = training_data()
    m = Kinetics().cuda()
    z, v, w, prev, u, rg, i, target = values
    far = ((z[:, :2] - z[:, 2:4]).norm(dim=1) > 49) & ((z[:, :2] - 112).abs().amax(1) < 80)
    a = torch.stack([u[far], prev[far]], -1).reshape(-1, 2).double()
    b = target[far, :2].flatten().double()
    m.free.copy_(torch.linalg.solve(a.T @ a, a.T @ b).float())
    steps = 9500
    spec = dict(
        seed=s,
        steps=steps,
        batch=768,
        source=file_digest(Path(__file__)),
        views=refs,
        episodes=len(grids),
        n=len(z),
        free=m.free.tolist(),
        params=sum(p.numel() for p in m.parameters()),
    )
    folder = OUT / f"fit_{s}"
    folder.mkdir(exist_ok=True)
    lock = folder / "plan.json"
    if lock.exists():
        assert read(lock) == spec
    else:
        save_json(lock, spec)
    if (folder / "receipt.json").exists():
        return
    print("training", len(z), len(grids), m.free.tolist(), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.012, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00004)
    for step in range(steps):
        batch = torch.randint(len(z), (768,), device="cuda")
        args = [q[batch] for q in [z, v, w, prev, u, rg]]
        pred = m(*args, grids[i[batch]])
        loss = F.smooth_l1_loss(pred / m.unit, target[batch] / m.unit, beta=0.08)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            print(step + 1, (pred - target[batch]).abs().mean(0).tolist(), flush=True)
    ck = folder / "net.pt"
    atomic_save(ck, dict(state=m.state_dict(), spec=spec))
    save_json(
        folder / "receipt.json", dict(source=spec["source"], plan=file_digest(lock), model=file_digest(ck))
    )


def load(s):
    folder = OUT / f"fit_{s}"
    meta = read(folder / "receipt.json")
    assert meta["model"] == file_digest(folder / "net.pt") and meta["source"] == file_digest(Path(__file__))
    x = torch.load(folder / "net.pt", map_location="cpu", weights_only=True)
    net = Kinetics()
    net.load_state_dict(x["state"])
    return net.eval(), meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    train(p.parse_args().seed)
