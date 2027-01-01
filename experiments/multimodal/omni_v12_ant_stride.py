"""Learn a phase-aware local inverse and JEPA from subsampled AntMaze RGB and actions.
No privileged state. A history of executed torques and a pair of center crops
expose the stride. Direction comes from the same textured-floor code as routing.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .omni_v12_ant_rhythm import Vision
from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import atomic_save, mlp
from .omni_v12_cycle import ROOT, read

ROOT_A = ROOT / "ant"
RGB = Path("/root/jepa-lab/data/hjepa/ant_train")


def encode_ground(x, spec):
    # This sparse median estimator is used only for training labels extracted
    # from past and future images. The inverse sees local relative motion.
    v = Vision(spec)
    b = torch.as_tensor(v.bias[1::3, 1::3], device=x.device, dtype=torch.float32)
    y = x[:, 1::3, 1::3].float()
    mask = (y[..., spec["channel"]] - spec["mode"]).abs() <= 1
    z = y[..., spec["dynamic"]] - b
    z = z.masked_fill(~mask[..., None], float("nan"))
    return z.flatten(1, 2).nanmedian(1).values


def subset(n, spec, device):
    # Replay from raw actions. rgb5[t] corresponds to global row 5*t.
    lens = np.load(RGB / "ep_len.npy", "r")[:n]
    assert np.all(lens == 402) and n % 5 == 0
    n_steps = int(lens.sum())
    rgb = np.load(RGB / "rgb5.npy", "r")[: n_steps // 5]
    actions = np.load(RGB / "action.npy", "r")[:n_steps]
    assert np.isfinite(actions).all(1).sum() == n_steps - n
    prev = torch.from_numpy(np.array(actions)).to(device)
    z = torch.empty(len(rgb), 2, device=device)
    crop = torch.empty((len(rgb), 32, 32, 3), dtype=torch.uint8, device=device)
    for j in range(0, len(z), 1024):
        part = torch.from_numpy(rgb[j : j + 1024].copy()).to(device)
        z[j : j + len(part)] = encode_ground(part, spec)
        crop[j : j + len(part)] = part[:, 16:48, 16:48]
    # Require two complete history chunks and room for all goals. Discard
    # any frames missing an unambiguous floor signal, without using state.
    rows = torch.arange(len(z), device=device)
    step = (rows * 5) % 402
    i = rows[(step >= 10) & (step <= 371)]
    valid = torch.isfinite(z[i[:, None] + torch.arange(-2, 7, device=device)]).all(2).all(1)
    print("rows", len(i), "usable", int(valid.sum()), flush=True)
    return crop, z, prev, i[valid]


class Stride(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        c = 3
        for k in (32, 48, 64):
            layers.extend([nn.Conv2d(c, k, 3, 2, 1, bias=False), nn.BatchNorm2d(k), nn.SiLU()])
            c = k
        self.visual = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * 16, 192), nn.LayerNorm(192))
        self.joint = mlp(192 * 2 + 82, 256, 512)
        self.inv = mlp(256 + 5, 40, 512)
        self.predict = mlp(256 + 40, 192 + 2, 512)

    def encode(self, x):
        return self.visual(x.permute(0, 3, 1, 2).float() / 127.5 - 1.0)

    def observe(self, now, old, history, velocity):
        return self.joint(torch.cat([now, old, history.flatten(1), velocity / 3.0], 1))

    def decide(self, h, delta):
        d = delta.norm(dim=1, keepdim=True)
        return self.inv(torch.cat([h, delta / 10.0, d / 10.0, 2.0 * delta / d.clamp_min(1.0)], 1)).view(
            -1, 5, 8
        )


def loss(model, data, n):
    crop, z, acts, valid = data
    device = valid.device
    i = valid[torch.randint(len(valid), (n,), device=device)]
    t = i * 5
    prior = acts[t[:, None] + torch.arange(-10, 0, device=device)]
    label = acts[t[:, None] + torch.arange(5, device=device)]
    now, old, future = model.encode(crop[torch.cat([i, i - 1, i + 1])]).chunk(3)
    blank = torch.rand(n, 1, device=device) < 0.15
    prior = prior.masked_fill(blank[:, :, None], 0.0)
    h = model.observe(now, torch.where(blank, now, old), prior, (z[i] - z[i - 1]).masked_fill(blank, 0.0))
    g = i + torch.randint(2, 7, (n,), device=device)
    delta = z[g] - z[i]
    y = model.decide(h, delta)
    imitation = F.mse_loss(y, label)
    prediction = model.predict(torch.cat([h, label.flatten(1)], 1))
    pos = F.smooth_l1_loss(prediction[:, -2:], (z[i + 1] - z[i]) / 3.0)
    latent = 1 - F.cosine_similarity(prediction[:, :-2].float(), future.detach().float(), dim=1).mean()
    # Instance matching across trajectories resists feature collapse.
    logits = F.normalize(prediction[:, :-2].float()) @ F.normalize(future.detach().float()).T / 0.09
    contrast = F.cross_entropy(logits, torch.arange(n, device=device))
    return imitation, pos, latent, contrast


def train(a):
    torch.manual_seed(a.seed)
    spec = read(ROOT_A / "rhythm_dev/plan.json")["encoder"]
    out = ROOT_A / a.name
    out.mkdir(exist_ok=True, parents=True)
    model = Stride().cuda().to(memory_format=torch.channels_last)
    cfg = dict(
        args=vars(a),
        source=file_digest(Path(__file__)),
        spec=spec,
        n=sum(p.numel() for p in model.parameters()),
        observations="rgb5.npy, action.npy, ep_len.npy only",
    )
    if (out / "plan.json").exists():
        assert read(out / "plan.json") == cfg
    if (out / "done.json").exists():
        return
    save_json(out / "plan.json", cfg)
    print(cfg, flush=True)
    data = subset(a.episodes, spec, "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, 0.00008)
    for k in range(1, a.steps + 1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inv, pos, latent, ce = loss(model, data, a.batch)
            total = inv + a.w * (0.5 * pos + 0.2 * latent + 0.06 * ce)
        if k % 200 == 0:
            print(
                k,
                "inverse, motion, cosine error, contrast",
                np.round([float(x.detach()) for x in [inv, pos, latent, ce]], 4),
                flush=True,
            )
            assert torch.isfinite(total)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
        if k in (2000, a.steps):
            path = out / f"model_{k}.pt"
            atomic_save(path, dict(state=model.state_dict(), spec=cfg))
            save_json(out / f"weights_{k}.json", dict(sha=file_digest(path)))
    save_json(out / "done.json", dict(step=a.steps, sha=file_digest(path)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default="stride_s0")
    p.add_argument("--episodes", type=int, default=5000)
    p.add_argument("--steps", type=int, default=8500)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--w", type=float, default=1.0)
    train(p.parse_args())
