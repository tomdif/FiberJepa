"""Fit joint inverse and command-conditioned visual momentum predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import omni_v12_impact_replay as capture
from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import atomic_save, mlp
from .omni_v12_cycle import read
from .omni_v12_impact_replay import DATA


def frame(z, u):
    # Row-vector action coordinates aligned to the initial direction toward
    # the object. Harmonics of order n require n rotations.
    v = torch.nn.functional.normalize(z[:, 0, 2:4] - z[:, 0, :2], dim=-1)
    c, s = v.unbind(1)
    R = torch.stack([c, -s, s, c], 1).view(-1, 2, 2)
    powers = [R, R, R]
    for _ in range(3):
        powers.append(powers[-1] @ R)
    out = (z.view(len(z), z.shape[1], 6, 1, 2) @ torch.stack(powers, 1)[:, None]).reshape_as(z)
    return out, u @ R, R


def observation(z, u, i):
    q = torch.arange(len(i), device=i.device)
    t = i[:, None] - torch.arange(4, device=i.device)
    x = z[q[:, None], t.clamp_min(0)]
    actions = u[q[:, None], (t - 1).clamp_min(0)].masked_fill((t < 1)[:, :, None], 0)
    off = (x[:, :, :2] - x[:, :, 2:4]) / 36
    delta = x[:, :-1] - x[:, 1:]
    return torch.cat(
        [
            off.flatten(1),
            x[:, 0, 4:],
            actions.flatten(1),
            delta[:, :, :4].flatten(1) / 10,
            delta[:, :, 4:].flatten(1),
        ],
        1,
    )


def desired(a, b):
    return torch.cat([(b[:, 2:4] - a[:, 2:4]) / 75, b[:, 4:]], 1)


def effect(a, b):
    return torch.cat([(b[:, :, :4] - a[:, None, :4]) / 45, b[:, :, 4:] - a[:, None, 4:]], 2)


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = mlp(60, 160, 256)
        self.inverse = mlp(170, 8, 256)
        self.future = mlp(176, 48, 320)


def train(a):
    torch.manual_seed(a.seed)
    poses = []
    controls = []
    rec = []
    for worker in range(6):
        p = DATA / f"part_{worker}.npz"
        receipt = read(p.with_suffix(".json"))
        assert (
            receipt["spec"]["script"] == file_digest(Path(capture.__file__))
            and file_digest(p) == receipt["sha"]
        )
        rec.append(receipt)
        with np.load(p) as data:
            poses.append(data["poses"])
            controls.append(data["actions"])
    out = DATA.parent / a.name
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(
        sources=rec,
        args=vars(a),
        code=file_digest(Path(__file__)),
        training_workers=[0, 1, 2, 3, 4],
        diagnostic=5,
    )
    if (out / "plan.json").exists():
        assert read(out / "plan.json") == spec
    save_json(out / "plan.json", spec)
    if (out / "done.json").exists():
        return
    device = "cuda"
    z, u, _ = frame(
        torch.from_numpy(np.concatenate(poses)).cuda(), torch.from_numpy(np.concatenate(controls)).cuda()
    )
    cutoff = len(z) - len(poses[-1])
    m = Dynamics().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 0.00008)

    def batch(n, valid=False):
        ids = torch.randint(cutoff if valid else 0, len(z) if valid else cutoff, (n,), device=device)
        i = torch.randint(0, 13, (n,), device=device)
        t = i[:, None] + torch.arange(8, device=device)
        hist = observation(z[ids], u[ids], i)
        actions = u[ids[:, None], t]
        y = effect(z[ids, i], z[ids[:, None], t[:, 1::2] + 1]).flatten(1)
        j = i + 4 + ((17 - i) * torch.rand(n, device=device)).long()
        g = desired(z[ids, i], z[ids, j])
        emb = m.core(hist)
        pred = m.future(torch.cat([emb, actions.flatten(1)], 1))
        inv = m.inverse(torch.cat([emb, g], 1))
        loss = F.smooth_l1_loss(pred, y, beta=0.15)
        inverse = F.smooth_l1_loss(inv, actions[:, :4].flatten(1), beta=0.2)
        return (
            loss,
            inverse,
            (pred[:, 38:40] - y[:, 38:40]).norm(dim=1).mean() * 45,
            y[:, 38:40].norm(dim=1).mean() * 45,
        )

    for it in range(1, a.steps + 1):
        cost, inv, _, _ = batch(512)
        opt.zero_grad(set_to_none=True)
        (cost + 0.4 * inv).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        lr.step()
        if it % 500 == 0:
            with torch.no_grad():
                metrics = np.round([v.item() for v in batch(2048, True)], 4).tolist()
                print(it, metrics, flush=True)
    target = out / "weights.pt"
    atomic_save(target, dict(spec=spec, state=m.state_dict()))
    save_json(out / "done.json", dict(sha=file_digest(target), val=metrics))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=5800)
    p.add_argument("--name", default="impact_s0")
    train(p.parse_args())
