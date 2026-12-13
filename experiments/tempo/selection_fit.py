"""Fit scores on eight independent attempts per training reset."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.transfer.records import require, sha

from .choice_data import dataset, unpack
from .survivors import BINS, EARLY, LATE, OUT, Continuation
from .tournament import CHOICES, FOLDER, GROUPS, REPEATS, TRAIN

MODES = {
    "paired": (0.55, 0.8),
    "single": (0.0, 0.8),
    "plain": (0.55, 0.0),
    "time": (0.0, 0.0),
}


def labels(entry):
    slot = entry.clamp(EARLY, LATE) - EARLY
    p = F.one_hot(slot, num_classes=BINS).float()
    delay = slot.float() + EARLY - 16
    return p, delay + 3 * (delay > 0).float()


def loss(net, sample):
    scene, paths, target, entry, mask = unpack(sample)
    scores, latent = net(scene, paths)
    hits, cost = labels(entry)
    den = mask.sum().clamp_min(1)
    cdf = scores.softmax(-1).cumsum(-1)
    nll = -(scores.log_softmax(-1) * hits).sum(-1)
    crps = (cdf - hits.cumsum(-1)).square().sum(-1)
    delta = net.risk(scores) - cost
    # Compare errors between active alternatives in the same scene at
    # the same tick. All prior movements may already differ.
    pair = mask[:, :, None] * mask[:, None, :]
    contrast = delta[:, :, None] - delta[:, None, :]
    # A one-command error matters, without treating a censored failure
    # as an observation of its complete recovery time.
    diff = F.smooth_l1_loss(contrast, torch.zeros_like(contrast), reduction="none", beta=1.5)
    value = (pair * diff).sum() / pair.sum().clamp_min(1)
    match = F.smooth_l1_loss(latent, target, reduction="none", beta=0.45).mean(-1)

    def scale(term):
        return (term * mask).sum() / den

    return torch.stack((scale(nll), scale(crps), value, scale(match)))


@torch.no_grad()
def first_choices(net, valid):
    """A retrospective diagnostic on validation launches, not a planner score."""
    first = valid[::CHOICES]
    summaries = []
    for chunk in first.split(256):
        z, path, _, entry, mask = unpack(chunk)
        require((mask == 1).all(), "Unexpected initial arrival")
        require((z == z[:, :1]).all(), "Different start")
        logit, _ = net(z, path)
        q = net.risk(logit)
        summaries.append(torch.stack([entry.float(), q], -1))
    rows = torch.cat(summaries)
    t, risk = rows.unbind(-1)
    hit = t <= 16

    def pick(n):
        rank = risk[:, :n].argmin(1, keepdim=True)
        chosen = t.gather(1, rank)
        return dict(
            chosen=int((chosen <= 16).sum()),
            mean_delay_bucket=float(chosen.mean()),
            mean_of_attempts=float(hit[:, :n].float().mean()),
            possible=int(hit[:, :n].any(1).sum()),
            unanimous=int(hit[:, :n].all(1).sum()),
        )

    return dict(resets=len(t), first_four=pick(4), all_eight=pick(REPEATS))


def train_one(tag, seed, samples, valid, meta, *, out, steps, batch, device):
    torch.manual_seed(seed)
    start = time.monotonic()
    name = out / f"{tag}_{seed}.pt"
    require(not name.exists(), str(name))
    config = dict(width=192, depth=4)
    model = Continuation(**config).to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    params = list(model.parameters())
    moving = list(teacher.parameters())
    max_lr = 0.0010
    opt = torch.optim.AdamW(params, lr=max_lr, weight_decay=0.025, fused=device == "cuda")
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr, steps, pct_start=0.085, cycle_momentum=False
    )
    weight = torch.tensor([1.0, 0.55, *MODES[tag]], device=device)
    print(tag, "parameters", sum(p.numel() for p in params), "groups", len(samples), flush=True)

    def gradient():
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(len(samples), (batch,), device=device)
        losses = loss(model, samples[idx])
        (weight * losses).sum().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.6)
        return losses.detach()

    history = []
    total = torch.zeros(4, device=device)
    cap = None
    k = 0
    # Space the validation rows evenly without random selection or using
    # the hold-out targets for early stopping.
    val = valid[:: max(1, len(valid) // 2048)].contiguous()
    for i in range(1, steps + 1):
        if i == 9 and device == "cuda":
            torch.cuda.synchronize()
            cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cap):
                result = gradient()
        if cap is None:
            result = gradient()
        else:
            cap.replay()
        opt.step()
        scheduler.step()
        with torch.no_grad():
            torch._foreach_lerp_(moving, params, max(0.01, 1.0 / i))
            total.add_(result)
            k += 1
            if i == 1 or i % 1000 == 0 or i == steps:
                scores = loss(teacher, val)
                require(torch.isfinite(scores + total).all(), "Divergence")
                record = first_choices(teacher, valid)
                elapsed = round(time.monotonic() - start, 2)
                history.append(
                    dict(
                        step=i,
                        train=(total / k).tolist(),
                        validation=scores.tolist(),
                        openings=record,
                        seconds=elapsed,
                    )
                )
                print(
                    tag,
                    i,
                    "val",
                    *(round(v, 4) for v in scores.tolist()),
                    "first4 / 8",
                    record["first_four"]["chosen"],
                    record["all_eight"]["chosen"],
                    elapsed,
                    flush=True,
                )
                k = 0
                total.zero_()

    checkpoint = dict(
        tag=tag,
        seed=seed,
        steps=steps,
        step=i,
        config=config,
        model=teacher.state_dict(),
        metadata=meta,
        batch=batch,
        weights=weight.tolist(),
        max_lr=max_lr,
        history=history,
    )
    with name.open("xb") as f:
        torch.save(checkpoint, f)
    print(name, sha(name), flush=True)


def fit(tags, folder=FOLDER, out=OUT, seed=0, steps=22000, batch=256, device="cuda", preview=0):
    require(steps >= 10 and batch >= 1, "Training schedule")
    require(not preview or out != OUT, "Use a separate preview folder")
    groups, train = (preview, preview - 2) if preview else (GROUPS, TRAIN)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    out.mkdir(parents=True, exist_ok=True)
    values = dataset(folder, device, groups, train)
    for tag in tags:
        train_one(tag, seed, *values, out=out, steps=steps, batch=batch, device=device)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tags", nargs="+", choices=list(MODES))
    cli.add_argument("--folder", type=Path, default=FOLDER)
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--steps", type=int, default=22000)
    cli.add_argument("--batch", type=int, default=256)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--preview", type=int, default=0)
    fit(**vars(cli.parse_args()))
