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
from .omni_v12_droid_path_cache import OUT, SHARDS, digest, load, save

TRAIN = SHARDS + EXTRA
PANEL = [11, 24]
SITES = [1, 7, 8]
RESULT = STAGE / "turnaround"


def lock():
    cfg = dict(
        shards=TRAIN,
        steps=3500,
        batch=96,
        seeds=SEEDS,
        code=digest(Path(__file__)),
        deps={
            k: digest(Path(__file__).with_name(f"omni_v12_droid_{k}.py"))
            for k in ["grasp_bridge", "arc", "minimax", "grasp_cache", "opposite", "motion_pair"]
        },
        sources={str(i): digest(STAGE / f"triplets_{i:02}.json") for i in TRAIN},
        primary="Inverse-only learning throughout vs the staged scene variant. Development diagnostics for reversal and predicting latent changes in both directions.",
        pretraining={k: digest(OUT / k / "plan.json") for k in ["arc_three", "inverse_three"]},
        panels=PANEL,
        sites=SITES,
        units="all eligible left views, no per-episode sampling",
        variants=["inverse", "reverse", "change"],
    )
    path = RESULT / "plan.json"
    if path.exists():
        assert load(path) == cfg
    else:
        save(path, cfg)
    return cfg


import torch.nn.functional as F

from .omni_v12_droid_arc import Arc
from .omni_v12_droid_motion_pair import transplant
from .omni_v12_droid_opposite import mates as pair_indices


def reciprocal(u):
    # Cumulative trajectory, implicitly padded with an origin.
    full = torch.cat([torch.zeros_like(u[:, :1]), u], 1)
    return full[:, :-1].flip(1) - full[:, -1:]


def inverse_base(seed):
    p = OUT / "inverse_three" / f"s{seed}_8500.pt"
    assert digest(p) == load(p.with_suffix(".json"))["weights"]
    a, b = [load(OUT / k / "plan.json") for k in ["arc_three", "inverse_three"]]
    assert a["jepa"] and not b["jepa"] and dict(b, jepa=True) == a
    m = Arc()
    m.load_state_dict(torch.load(p, weights_only=True, map_location="cpu")["state"])
    return m.eval().cuda().to(memory_format=torch.channels_last).requires_grad_(False)


class Motion(Contact):
    def objective(self, x, goal, mid, variant):
        x = transplant(x)
        if variant == "reverse":
            change = torch.rand((len(x), 1, 1), device=x.device) < 0.50
            goal = torch.where(change, reciprocal(goal), goal)
            x = torch.where(change[:, :, :, None, None], x.flip(1), x)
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
        if variant != "inverse":
            loss = loss + 0.4 * contact
        if variant == "change":
            # Predict latent change from one endpoint, conditioned on the
            # displacement sequence. Both cameras are positive matches.
            for a, b, move in [(z[:, 0], z[:, 1], goal), (z[:, 1], z[:, 0], reciprocal(goal))]:
                dz = self.net.forward_effect(torch.cat((a, (move / self.net.scale).flatten(1)), 1))
                pred = F.normalize(dz, dim=1)
                target = F.normalize((b - a).detach(), dim=1)
                # Different views of the same movement need not have
                # identical image embeddings. Use within-camera negatives.
                N = len(x) // 2
                logits = pred.reshape(2, N, -1) @ target.reshape(2, N, -1).transpose(1, 2) / 0.13
                loss = loss + 0.022 * F.cross_entropy(
                    logits.flatten(0, 1), torch.arange(N, device=x.device).repeat(2)
                )
        return loss


def train(cfg, root, seed, data, dev, variant):
    from .omni_v12_droid_grasp_bridge import encode

    torch.manual_seed(seed)
    frozen = inverse_base(seed) if variant == "inverse" else backbone(seed)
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
    p.add_argument("--variant", choices=["inverse", "reverse", "change", "lock"], required=True)
    a = p.parse_args()
    if a.variant == "lock":
        lock()
    else:
        run(a.variant)
