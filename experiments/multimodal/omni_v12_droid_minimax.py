"""Weakest-link training for contact-centered paths.

Discrete Frechet has a sparse subgradient. Treat the maximizing pair along the
best ordered correspondence as a training example, alongside a dense loss.
The highest error on a six-segment path can be at the detour, not the end.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_droid_arc import SEEDS, Arc, path, score
from .omni_v12_droid_grasp_bridge import Bridge, backbone
from .omni_v12_droid_grasp_cache import EXTRA, STAGE, merge
from .omni_v12_droid_path_cache import SHARDS, digest, save


def bottleneck(a, b):
    """Subgradient of discrete Fréchet, including the shared origin."""
    zero = a[:, :1] * 0
    x = torch.cat([zero, a], 1)
    y = torch.cat([zero, b], 1)
    d = (x[:, :, None] - y[:, None, :]).norm(dim=3)
    with torch.no_grad():
        q = d.detach().clone()
        q[:, 0] = q[:, 0].cummax(1).values
        q[:, :, 0] = q[:, :, 0].cummax(1).values
        for i in range(1, x.shape[1]):
            for j in range(1, y.shape[1]):
                m = torch.minimum(torch.minimum(q[:, i - 1, j - 1], q[:, i - 1, j]), q[:, i, j - 1])
                q[:, i, j] = torch.maximum(q[:, i, j], m)
        index = (d.flatten(1) - q[:, -1:, -1]).abs().argmin(1)
    return torch.gather(d.flatten(1), 1, index[:, None]).squeeze(1)


class Contact(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = Arc()
        self.head = Bridge()

    def latent(self, x):
        b, t = x.shape[:2]
        im = x.flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if self.training:
            factor = 1 + 0.10 * torch.randn(b, 1, 1, 1, 1, device=x.device)
            offset = 0.09 * torch.randn(b, 1, 3, 1, 1, device=x.device)
            im = (im.view(b, t, 3, im.shape[-2], im.shape[-1]) * factor + offset).flatten(0, 1)
        return self.net.read(self.net.cnn(im.contiguous(memory_format=torch.channels_last))).reshape(b, t, -1)

    def forward(self, x):
        assert x.shape[1] == 2
        z = self.latent(x)
        chord, old = self.net.estimate(z)
        u, contact = self.head(z, old)
        return u.float() * self.net.scale, chord.float() * self.net.scale, contact.float(), z.float()

    def loss(self, x, goal, mid, penalty):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, c, guess, z = self(x)
        xyz = y[..., :3]
        tgt = goal[..., :3]
        floor = tgt.norm(dim=2).amax(1).clamp_min(0.04)
        error = (xyz - tgt).norm(dim=2)
        dense = 0.6 * error.mean(1) + 0.2 * error[:, -1] + 0.2 * error[:, 2]
        if penalty:
            limiting = bottleneck(xyz, tgt)
            dense = 0.43 * dense + 0.57 * limiting
        metric = (dense / floor).mean()
        angle = ((y - goal) / self.net.scale)[..., 3:].abs().mean()
        # The teacher is frozen. Neither its input nor its embedding reaches
        # the acting model. The contact target subtracts static appearance.
        contact = F.smooth_l1_loss(guess, mid) + 0.3 * (1 - F.cosine_similarity(guess, mid)).mean()
        endpoint = (c[:, :3] - tgt[:, -1]).norm(dim=1).mean()
        return metric + 0.13 * angle + 0.4 * contact + 0.55 * endpoint


@torch.inference_mode()
def assess(net, images, y):
    net.eval()
    u, c = [
        torch.cat(o).cpu().numpy()
        for o in zip(*(net(chunk.cuda())[:2] for chunk in torch.as_tensor(images).split(96)))
    ]
    a = path(c, u)
    r, h = score(a, y)
    return dict(
        mean=float(np.nanmean(r)),
        moving=float(np.mean(r[h >= 0.08])),
        median=float(np.nanmedian(r)),
        err=float(np.mean(np.linalg.norm((a - y)[..., :3].sum(1), axis=1))),
    )


def train(cfg, root, seed, data, dev):
    from .omni_v12_droid_grasp_bridge import encode

    torch.manual_seed(seed)
    frozen = backbone(seed)
    x, y, ids = data
    z, _, _ = encode(frozen, x)
    mid = z[:, 1] - 0.5 * (z[:, 0] + z[:, 2])
    frames = torch.as_tensor(x[:, [0, -1]], device="cuda")
    gt = torch.as_tensor(y, device="cuda").cumsum(1)[:, 5::6]
    net = Contact()
    net.net.load_state_dict(frozen.state_dict())
    net.to("cuda", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        [dict(params=net.net.parameters(), lr=0.00006), dict(params=net.head.parameters(), lr=0.0005)],
        weight_decay=0.04,
        fused=True,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], 1e-6)
    tic = time.perf_counter()
    for step in range(1, cfg["steps"] + 1):
        net.train()
        j = torch.randint(len(x), (cfg["batch"],), device="cuda")
        opt.zero_grad(set_to_none=True)
        loss = net.loss(frames[j], gt[j], mid[j], cfg["minimax"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sch.step()
        if step % 500 == 0 or step in (1, cfg["steps"]):
            stats = assess(net, *dev[:2])
            elapsed = time.perf_counter() - tic
            print(
                seed,
                step,
                round(elapsed, 1),
                round(float(loss.detach()), 4),
                {k: round(v, 4) for k, v in stats.items()},
            )
    dest = root / f"fit_{seed}.pt"
    torch.save(net.eval().state_dict(), dest)
    save(
        dest.with_suffix(".json"),
        dict(
            seed=seed,
            seconds=elapsed,
            dev=stats,
            weights=digest(dest),
            params=sum(p.numel() for p in net.parameters()),
        ),
    )


def main(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ns = SHARDS + EXTRA[: args.extra]
    root = STAGE / args.name
    assert not (root / "plan.json").exists()
    cfg = dict(
        shards=ns,
        minimax=not args.mean,
        steps=args.steps,
        batch=96,
        seeds=args.seeds,
        code=digest(Path(__file__)),
        sources={str(n): digest(STAGE / f"triplets_{n:02}.json") for n in ns},
        primary="final step no test tuning",
    )
    save(root / "plan.json", cfg)
    data, dev = [merge(ns, role) for role in ["train", "dev"]]
    assert set(data[2]).isdisjoint(dev[2])
    print("train", len(data[0]), "episodes", len(set(data[2])), "dev", len(dev[0]))
    for s in args.seeds:
        train(cfg, root, s, data, dev)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--extra", type=int, default=0)
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--mean", action="store_true")
    main(p.parse_args())
