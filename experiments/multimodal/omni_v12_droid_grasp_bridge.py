"""A frozen-encoder midpoint JEPA for centered grasp tasks.

Train to infer the hidden contact frame from the two visible endpoints. Its
target is the deviation in embedding space from a straight interpolation,
so a time-invariant background cancels. The decoder predicts motions only.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .omni_v12_droid_arc import SEEDS, Arc, path, score
from .omni_v12_droid_grasp_cache import EXTRA, STAGE, merge
from .omni_v12_droid_path_cache import OUT, SHARDS, digest, load, save


def mlp(i, o, h=384):
    return nn.Sequential(
        nn.Linear(i, h),
        nn.LayerNorm(h),
        nn.SiLU(),
        nn.Dropout(0.18),
        nn.Linear(h, h),
        nn.SiLU(),
        nn.Linear(h, o),
    )


class Bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.contact = mlp(256 * 3 + 42, 256)
        self.motion = mlp(256 * 4 + 42, 42)
        self.register_buffer("bias", torch.zeros(4, 18))

    def forward(self, z, old):
        a, b = z[:, 0], z[:, -1]
        delta = b - a
        x = torch.cat((a, b, delta, old.flatten(1)), 1)
        offset = self.contact(x)
        u = self.motion(torch.cat((x, offset), 1)).view(-1, 6, 7)
        return u + 0.55 * old, offset

    def objective(self, z, old, y, weight):
        u, offset = self(z, old)
        # Both sides should imply the same hidden frame.
        d = u - y
        inv = (d[..., :3].norm(dim=-1)).mean() + 0.15 * d[..., 3:].abs().mean()
        inv += 0.55 * (d[:, [2, 5], :3].norm(dim=-1)).mean()
        target = z[:, 1] - 0.5 * (z[:, 0] + z[:, 2])
        error = F.smooth_l1_loss(offset, target) + 0.5 * (1 - F.cosine_similarity(offset, target)).mean()
        return inv + weight * error


def backbone(seed):
    file = OUT / f"arc_three/s{seed}_8500.pt"
    expected = load(OUT / "eval_bench/plan.json")["weights"][f"arc_three/{seed}"]
    assert digest(file) == expected
    m = Arc()
    m.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["state"])
    return m.eval().cuda().to(memory_format=torch.channels_last).requires_grad_(False)


@torch.no_grad()
def encode(m, x):
    parts = []
    for v in torch.as_tensor(x).split(128):
        im = v.cuda().flatten(0, 1).permute(0, 3, 1, 2).float() / 127.5 - 1
        z = m.read(m.cnn(im)).view(len(v), v.shape[1], 256)
        parts.append(z)
    z = torch.cat(parts)
    chord, p = m.estimate(z[:, [0, -1]])
    return z, p, chord


def curves(m, net, z, old, c):
    assert z.shape[1] == 2
    with torch.no_grad():
        net.eval()
        y, _ = net(z, old)
        factor = torch.cat([old[:, -1, :3], torch.ones_like(c[:, :1])], 1)
        template = (factor @ net.bias).reshape(-1, 6, 3)
        calibrated = old.clone()
        calibrated[..., :3] = template
        avg = net.bias[-1].reshape(1, 6, 3)
        prior = torch.zeros_like(old)
        prior[..., :3] = avg
        raw = {
            k: (v * m.scale).cpu().numpy()
            for k, v in dict(
                original=old, bridge=y, blend=(old + y) * 0.5, calibrated=calibrated, constant=prior
            ).items()
        }
        return {k: path((c * m.scale).cpu().numpy(), v) for k, v in raw.items()}


def train(seed, images, actions, dev, dest, cfg):
    model = backbone(seed)
    z, old, c = encode(model, images)
    dz, do, dc = encode(model, dev[0])
    gt = torch.as_tensor(actions, device="cuda").cumsum(1)[:, 5::6] / model.scale
    print(seed, len(z), "samples")
    for key, alpha in [("predict", 1.5), ("control", 0.0)]:
        torch.manual_seed(seed)
        net = Bridge().cuda()
        x = torch.cat([gt[:, -1, :3], torch.ones_like(c[:, :1])], 1)
        net.bias.copy_(torch.linalg.lstsq(x, gt[:, :, :3].reshape(-1, 18)).solution)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0005, fused=True, weight_decay=0.02)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], 0.00003)
        tic = time.perf_counter()
        for i in range(1, cfg["steps"] + 1):
            j = torch.randint(len(z), (cfg["batch"],), device=z.device)
            opt.zero_grad(set_to_none=True)
            loss = net.objective(z[j], old[j], gt[j], alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            schedule.step()
        ck = dest / f"{key}_{seed}.pt"
        torch.save(net.eval().state_dict(), ck)
        scores = {}
        for mode, a in curves(model, net, dz, do, dc).items():
            r, h = score(a, dev[1])
            scores[mode] = dict(
                mean=float(np.nanmean(r)), moving=float(r[h >= 0.08].mean()), median=float(np.nanmedian(r))
            )
        print(
            key,
            seed,
            {k: round(v["mean"] * 100, 2) for k, v in scores.items()},
            "moving",
            round(100 * scores["bridge"]["moving"], 2),
        )
        save(
            ck.with_suffix(".json"),
            dict(
                seed=seed,
                loss=float(loss),
                parameters=sum(p.numel() for p in net.parameters()),
                seconds=time.perf_counter() - tic,
                weights=digest(ck),
                scores=scores,
            ),
        )


def run(args):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    ids = SHARDS + EXTRA[: args.extra]
    dest = STAGE / args.name
    cfg = dict(
        shards=ids,
        receipts={str(i): digest(STAGE / f"triplets_{i:02}.json") for i in ids},
        steps=args.steps,
        batch=192,
        seeds=SEEDS,
        source=digest(Path(__file__)),
        base=digest(OUT / "eval_bench/plan.json"),
        primary="predict/bridge, equal-weight mean across three fits",
    )
    assert not (dest / "plan.json").exists()
    save(dest / "plan.json", cfg)
    x, actions, train_ids = merge(ids, "train")
    dev = merge(ids, "dev")
    assert set(train_ids).isdisjoint(dev[2])
    for seed in SEEDS:
        train(seed, x, actions, dev, dest, cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--extra", type=int, default=0)
    p.add_argument("--steps", type=int, default=1300)
    run(p.parse_args())
