"""Test loss on differences between two predictions made from one observation.

Contrast A and B are both unobserved. The input and absolute visual token
loss are identical across conditions. In each update the paired terms can
compare differences of physical motion cues or of the full embedding.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.transfer.records import require, sha

from .cache import BASE, DEST, TEACHER, R
from .data import load
from .fit import BATCH, FITS, OUT, STEPS, quick, restore
from .model import CODE, Contrast, access
from .replay import ROOT, archive

TREATMENTS = ("absolute", "relative_pose", "relative_code", "both")
COLUMNS = ("loss", "pose", "code", "pair_pose", "pair_code")


def triplets(valid):
    """Enumerate (row, witness, option A, option B) once, with A < B."""
    pairs = torch.triu(valid, diagonal=1)
    return (
        (valid[..., :, None] & valid[..., None, :] & pairs[:, None]).flatten().nonzero().flatten()
    )


def unpack(code):
    b = code % R
    a = code.div(R, rounding_mode="floor") % R
    witness = code.div(R * R, rounding_mode="floor") % R
    row = code.div(R**3, rounding_mode="floor")
    return row.repeat(2), witness.repeat(2), torch.cat((a, b))


def separation(pred, target, unit):
    """Softly downweight near-identical outcomes and keep zero vectors finite."""

    def difference(x):
        a, b = x.chunk(2)
        return (a - b) / unit

    p = difference(pred)
    t = difference(target)
    length = t.norm(dim=-1)
    weight = length / (length + 0.25)
    # Offsetting both norms by a floor prevents a directional singularity.
    denom = (p.square().sum(-1) + 0.01).sqrt() * (length.square() + 0.01).sqrt()
    cosine = (p * t).sum(-1) / denom
    size = F.smooth_l1_loss(p.norm(dim=-1).log1p(), length.log1p(), beta=0.25, reduction="none")
    return (weight * (1.0 - cosine) + size).mean()


def objective(model, arm, data, triple):
    row, i, j = unpack(triple)
    x = access(data, row, i, j)
    y, z, _, _ = model(x, True)
    truth = data["observed"][row, j]
    target = data["encoded"][row, j, :CODE].float()
    d = y - truth

    def length(v):
        return (v.square().sum(-1) + 0.1**2).sqrt()

    def motion(v):
        return torch.cat([v[:, 2:4], 24.5 * v[:, 4:6]], -1)

    scale = 1 + 0.32 * x["length"].flatten()
    pose = ((length(d[:, :2]) * 0.23 + length(d[:, 2:4]) + length(d[:, 4:6] * 24.5)) / scale).mean()
    absolute = F.smooth_l1_loss(z, target, beta=0.12)
    pair_pose = separation(motion(y), motion(truth), 6.0)
    pair_code = separation(z, target, 1.0)
    loss = pose + 6 * absolute
    if arm in ("relative_pose", "both"):
        loss = loss + 0.65 * pair_pose
    if arm in ("relative_code", "both"):
        loss = loss + 0.65 * pair_code
    return loss, torch.stack([loss, pose, absolute, pair_pose, pair_code]).detach()


def fit(data, dev, examples, arm, seed, device):
    torch.manual_seed(seed)
    model = Contrast().to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0015, weight_decay=1e-4, fused=device.startswith("cuda")
    )
    gen = torch.Generator(device=device).manual_seed(4821936 + seed)
    bank = dev["valid"].nonzero(as_tuple=True)
    probe = torch.randint(len(bank[0]), (32768,), device=device, generator=gen)
    monitor = tuple(col[probe] for col in bank)
    logs = []
    sums = torch.zeros(len(COLUMNS), device=device)
    start = time.monotonic()
    for k in range(1, STEPS + 1):
        take = torch.randint(len(examples), (BATCH // 2,), device=device, generator=gen)
        opt.param_groups[0]["lr"] = (
            0.0015 * min(k / 200.0, 1.0) * (0.55 + 0.45 * math.cos(math.pi * k / STEPS))
        )
        opt.zero_grad(set_to_none=True)
        loss, terms = objective(model, arm, data, examples[take])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sums += terms
        if k % 1000 == 0:
            require(torch.isfinite(sums).all(), "Non-finite loss")
            metrics = quick(model, "joint", dev, monitor)
            logs.append(
                dict(
                    through=k,
                    train=dict(zip(COLUMNS, (sums / 1000).tolist(), strict=True)),
                    dev=metrics,
                )
            )
            print(
                arm,
                seed,
                k,
                round(float(sums[0]) / 1000, 4),
                round(metrics[0], 4),
                round(time.monotonic() - start, 1),
                flush=True,
            )
            sums.zero_()
    record = dict(
        arm=arm,
        seed=seed,
        steps=STEPS,
        model=model.cpu().state_dict(),
        history=logs,
        params=sum(p.numel() for p in model.parameters()),
        teacher=sha(TEACHER),
        visual=sha(BASE),
        fit=sha(__file__),
        model_source=sha(Path(__file__).with_name("model.py")),
        cache=sha(DEST / "format.json"),
    )
    file = OUT / f"{arm}_{seed}.pt"
    tmp = file.with_suffix(".part")
    torch.save(record, tmp)
    tmp.replace(file)


def run(seeds, device, action):
    torch.set_num_threads(2)
    if action == "train":
        torch.set_float32_matmul_precision("high")
        OUT.mkdir(parents=True, exist_ok=True)
        data = load("train", device, ground=False)
        dev = load("dev", device, ground=False)
        combos = triplets(data["valid"])
        print("triples", len(combos), flush=True)
    else:
        torch.set_float32_matmul_precision("highest")
        d = load(action, device, ground=False)
    for seed in seeds:
        for arm in TREATMENTS:
            if action == "train" and not (OUT / f"{arm}_{seed}.pt").exists():
                fit(data, dev, combos, arm, seed, device)
            net = restore(OUT, arm, seed, device)
            if action != "train":
                print(arm, seed, flush=True)
                # Every method here uses both visual records at inference.
                archive(d, "joint", net, ROOT / action / f"{arm}_{seed}", action == "dev")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["train", "dev", "extension"])
    cli.add_argument("--seeds", nargs="+", choices=FITS, type=int, default=[0])
    cli.add_argument("--device", default="cuda")
    run(**vars(cli.parse_args()))
