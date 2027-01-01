"""Compare paired motion across cameras under independent static background changes.
Backbone and the per-sample goal path are held fixed across objectives.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .omni_v12_droid_arc import SEEDS, dataset_index
from .omni_v12_droid_grasp_bridge import backbone
from .omni_v12_droid_grasp_cache import EXTRA, STAGE, merge, split_sites
from .omni_v12_droid_minimax import Contact, assess
from .omni_v12_droid_path_cache import SHARDS, digest, load, save

TRAIN = SHARDS + EXTRA
PANEL = [11, 24]
SITES = [1, 7, 8]
RESULT = STAGE / "scene_controls"


def lock():
    cfg = dict(
        shards=TRAIN,
        steps=3500,
        batch=96,
        seeds=SEEDS,
        code=digest(Path(__file__)),
        deps={
            k: digest(Path(__file__).with_name(f"omni_v12_droid_{k}.py"))
            for k in ["grasp_bridge", "arc", "minimax", "grasp_cache", "opposite"]
        },
        sources={str(i): digest(STAGE / f"triplets_{i:02}.json") for i in TRAIN},
        primary="Site macro at new 1 and 7. Background transplant vs raw RGB. Matched control omitting the contact forecast, and a background perturbation without a movement mask.",
        panels=PANEL,
        sites=SITES,
        units="all eligible left views, no per-episode sampling",
        variants=["pure_path", "mix", "wrong"],
    )
    path = RESULT / "plan.json"
    if path.exists():
        assert load(path) == cfg
    else:
        save(path, cfg)
    return cfg


import torch.nn.functional as F

from .omni_v12_droid_opposite import mates as pair_indices


def transplant(x):
    """Keep changed cells and their context. Replace stationary regions with a different scene."""
    b, _, h, w, c = x.shape
    d = (x[:, 1].float() - x[:, 0].float()).abs().mean(3, keepdim=True).permute(0, 3, 1, 2)
    p = F.avg_pool2d(d, 5, 1, 2)
    p = F.max_pool2d((p.sub(9) / 24).clamp(0.0, 1.0), 9, 1, 4)
    p = F.avg_pool2d(p, 9, 1, 4, count_include_pad=False).permute(0, 2, 3, 1)[:, None]
    w = torch.rand((b, 1, 1, 1, 1), device=x.device) * 0.88
    bg = x[:, 0:1].roll(3, 0).float()
    return x.float() + w * (1 - p) * (bg - x.float())


def paired_motion(z):
    """Scene-independent agreement on the latent time difference.
    Reversed transitions are negatives even for a matching scene.
    """
    a, b = F.normalize((z[:, 1] - z[:, 0]).float(), dim=1).chunk(2)
    positive = a @ b.T / 0.14
    lbl = torch.arange(len(a), device=a.device)

    def loss(l):
        return F.cross_entropy(torch.cat([l, -l], dim=1), lbl)

    return 0.5 * (loss(positive) + loss(positive.T))


class Motion(Contact):
    def objective(self, x, goal, mid, variant):
        if variant == "mix":
            w = torch.rand((len(x), 1, 1, 1, 1), device=x.device) * 0.88
            x = x.float() + w * (x[:, 0:1].roll(3, 0).float() - x.float())
        else:
            x = transplant(x)
        if variant == "wrong":
            mid = mid.roll(7, 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y, c, guess, z = self(x)
        xyz = y[..., :3]
        tgt = goal[..., :3]
        floor = tgt.norm(dim=2).amax(1).clamp_min(0.04)
        e = (xyz - tgt).norm(dim=2)
        dense = 0.6 * e.mean(1) + 0.2 * e[:, -1] + 0.2 * e[:, 2]
        metric = (dense / floor).mean()
        angle = ((y - goal) / self.net.scale)[..., 3:].abs().mean()
        contact = F.smooth_l1_loss(guess, mid) + 0.3 * (1 - F.cosine_similarity(guess, mid)).mean()
        endpoint = (c[:, :3] - tgt[:, -1]).norm(dim=1).mean()
        loss = metric + 0.13 * angle + 0.55 * endpoint
        if variant != "pure_path":
            loss = loss + 0.4 * contact
        if variant in {"align", "joint"}:
            loss = loss + 0.058 * paired_motion(z)
        return loss


def train(cfg, root, seed, data, dev, variant):
    from .omni_v12_droid_grasp_bridge import encode

    torch.manual_seed(seed)
    frozen = backbone(seed)
    x, y, ids = data
    z, _, _ = encode(frozen, x)
    mid = z[:, 1] - 0.5 * (z[:, 0] + z[:, 2])
    keep, twin = pair_indices(ids, y)
    mid = mid[keep]
    anchor = torch.tensor(
        [j for j, (a, b) in enumerate(zip(keep, twin, strict=True)) if a < b], device="cuda"
    )
    inverse = torch.tensor(np.searchsorted(keep, twin), device="cuda")
    assert len(anchor) * 2 == len(keep) and torch.equal(
        inverse[inverse], torch.arange(len(keep), device="cuda")
    )
    x = x[keep]
    y = y[keep]
    frames = torch.as_tensor(x[:, [0, -1]], device="cuda")
    gt = torch.as_tensor(y, device="cuda").cumsum(1)[:, 5::6]
    net = Motion()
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
        a = anchor[torch.randint(len(anchor), (cfg["batch"] // 2,), device="cuda")]
        j = torch.cat([a, inverse[a]])
        opt.zero_grad(set_to_none=True)
        loss = net.objective(frames[j], gt[j], mid[j], variant)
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
            variant=variant,
            views=len(keep),
            episodes=len(keep) // 2,
            protocol=digest(RESULT / "plan.json"),
            dev=stats,
            weights=digest(dest),
            params=sum(p.numel() for p in net.parameters()),
        ),
    )


def run(variant):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    cfg = lock()
    sites, _ = split_sites()
    assert all(sites[sid] not in SITES for _, role, sid, _, _ in dataset_index(SHARDS) if role == "train")
    root = RESULT / variant
    root.mkdir(exist_ok=True)
    data, dev = [merge(TRAIN, role) for role in ["train", "dev"]]
    assert set(data[2]).isdisjoint(dev[2])
    for seed in SEEDS:
        f = root / f"fit_{seed}.json"
        if f.exists():
            assert load(f)["weights"] == digest(f.with_suffix(".pt")) and load(f)["protocol"] == digest(
                RESULT / "plan.json"
            )
        else:
            train(cfg, root, seed, data, dev, variant)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["pure_path", "mix", "wrong", "lock"], required=True)
    a = p.parse_args()
    if a.variant == "lock":
        lock()
    else:
        run(a.variant)
