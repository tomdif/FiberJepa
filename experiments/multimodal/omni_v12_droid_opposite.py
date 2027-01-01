"""Can a second exterior camera teach a one-camera path predictor? Fit the same
network with within-camera and opposite-camera hidden contact targets. Test
frames remain a single pair in one camera. Uses measured training motion.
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
PANEL = [10, 25, 26]
SITES = [1, 7, 8]
RESULT = STAGE / "two_views"


def lock():
    cfg = dict(
        shards=TRAIN,
        steps=3500,
        batch=96,
        seeds=SEEDS,
        code=digest(Path(__file__)),
        deps={
            k: digest(Path(__file__).with_name(f"omni_v12_droid_{k}.py"))
            for k in ["grasp_bridge", "arc", "minimax", "grasp_cache"]
        },
        sources={str(i): digest(STAGE / f"triplets_{i:02}.json") for i in TRAIN},
        primary="Macro mean Frechet skill, opposite minus same camera midpoint, single incoming view. New records only at sites 1, 7 and 8 with at least 50 qualified clips. No support at test.",
        panels=PANEL,
        sites=SITES,
        units="all eligible left views, no per-episode sampling",
        variants=["same", "opposite"],
    )
    path = RESULT / "plan.json"
    if path.exists():
        assert load(path) == cfg
    else:
        save(path, cfg)
    return cfg


def mates(ids, source):
    pair = {}
    rows = []
    for i in TRAIN:
        for role, sid, view, site, t in load(STAGE / f"triplets_{i:02}.json")["rows"]:
            if role != "train":
                continue
            assert site not in SITES
            pair[(sid, view, t)] = len(rows)
            rows.append((sid, view, t))
    assert [sid for sid, _, _ in rows] == ids
    keep = []
    twin = []
    for j, (sid, view, t) in enumerate(rows):
        k = pair.get((sid, 1 - view, t))
        if k is not None and np.allclose(source[j], source[k], atol=1e-6):
            keep.append(j)
            twin.append(k)
    assert len(keep) > 19000 and set(keep) == set(twin)
    return np.array(keep), np.array(twin)


def train(cfg, root, seed, data, dev, variant):
    from .omni_v12_droid_grasp_bridge import encode

    torch.manual_seed(seed)
    frozen = backbone(seed)
    x, y, ids = data
    z, _, _ = encode(frozen, x)
    mid = z[:, 1] - 0.5 * (z[:, 0] + z[:, 2])
    keep, twin = mates(ids, y)
    mid = mid[twin if variant == "opposite" else keep]
    x = x[keep]
    y = y[keep]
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
        loss = net.loss(frames[j], gt[j], mid[j], False)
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
    p.add_argument("--variant", choices=["opposite", "same", "lock"], required=True)
    a = p.parse_args()
    if a.variant == "lock":
        lock()
    else:
        run(a.variant)
