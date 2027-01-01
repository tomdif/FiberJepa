"""Extend one shared model per seed from five to eight axes using nine sources."""

import argparse
import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_branch_fit as data
from . import omni_v12_path_test as prev
from . import omni_v12_way_guide as guide
from .omni_v12_cache import file_digest, save_json

FITS = (3072, 3073, 3074)
STEPS = 4800
BATCH = 108
ROOT = data.OUT.parent / "way_fit"
WEIGHTS = Path("scratch/v12_shared_way")
read = data.read


def sample(source, offsets, sizes):
    images, u, m = source
    dev = u.device
    idx = (
        offsets[:, None] + (torch.rand(len(sizes), BATCH // len(sizes), device=dev) * sizes[:, None]).long()
    ).flatten()
    gap = torch.randint(1, 9, (BATCH,), device=dev)
    gap = torch.where(torch.rand(BATCH, device=dev) < 0.35, 6, gap)
    start = (torch.rand(BATCH, device=dev) * (11 - gap)).long()
    rgb = images[idx[:, None], torch.stack([start, start + 1, start + gap], 1)]
    tape = u[idx].flatten(1, 2)
    origin = start[:, None] * 4
    j = origin + torch.arange(-5, 0, device=dev)
    visible = (j >= 0) & (torch.rand(BATCH, 1, device=dev) > 0.25)
    row = torch.arange(BATCH, device=dev)[:, None]
    history = tape[row, j.clamp_min(0)] * visible[:, :, None]
    actions = tape[row, origin + torch.arange(4, device=dev)]
    return rgb, history, actions, m[idx, None, :], torch.stack([idx, start, gap], 1)


def objective(net, rgb, h, u, mask, scale):
    n = len(rgb)
    shape = (n, 1, 1, 1, 3)
    rgb = (
        rgb.float() * torch.empty(shape, device=u.device).uniform_(0.97, 1.03)
        + torch.empty(shape, device=u.device).uniform_(-2, 2)
    ).clamp(0, 255)
    z, v, g = net.encoder(rgb.flatten(0, 1)).unflatten(0, (n, 3)).unbind(1)
    b, a, via = guide.proposal(net, z, g, h, mask)
    actual = net.commands(z, v, h) * mask
    pred = net.next_state(z, u, h)
    swaps = u.unflatten(0, (9, -1)).roll(1, 1).flatten(0, 1)
    alt = net.next_state(z, swaps, h)
    with torch.autocast("cuda", enabled=False):
        # Scale estimated once from the training observations of each replay source.
        def err(y):
            d = (y - u) / scale

            def robust(x):
                return (F.smooth_l1_loss(x, torch.zeros_like(x), beta=0.33, reduction="none") * mask).sum(
                    (1, 2)
                ) / (x.shape[1] * mask.sum((1, 2)))

            return 0.22 * (robust(d) + 0.9 * robust(d.mean(1, keepdim=True)))

        def endpoint(y):
            return 1 - F.cosine_similarity(y, v.detach())

        def near(y):
            yn = F.normalize(y.unflatten(0, (9, -1)), dim=-1)
            vn = F.normalize(v.detach().unflatten(0, (9, -1)), dim=-1)
            sim = yn @ vn.transpose(1, 2)
            return endpoint(y).mean() + 0.1 * F.cross_entropy(
                sim.flatten(0, 1) / 0.07, torch.arange(n // 9, device=u.device).repeat(9)
            )

        direct, local, route = err(a), err(actual), err(via)
        spread = F.relu(0.48 - z.unflatten(0, (9, -1)).std(1, unbiased=False)).mean()
        rank = F.relu(0.03 + endpoint(pred) - endpoint(alt)).mean()
        transition = near(pred)
        waypoint = near(b)
        loss = (
            direct.mean()
            + 0.6 * local.mean()
            + 0.5 * route.mean()
            + 0.25 * transition
            + 0.20 * waypoint
            + 0.1 * spread
            + 0.25 * rank
        )
        extra = torch.stack(
            [
                loss,
                transition,
                waypoint,
                spread,
                rank,
                local.mean(),
                (endpoint(pred) < endpoint(alt)).float().mean(),
            ]
        )
        return loss, torch.cat([extra, direct.reshape(9, -1).mean(1), route.reshape(9, -1).mean(1)]).detach()


def train(fit, replay, groups, index):
    dest = ROOT / str(fit)
    dest.mkdir(exist_ok=True, parents=True)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    final = WEIGHTS / f"guide_{fit}.pt"
    assert not final.exists() and not (dest / "plan.json").exists()
    seed = 121580 + fit
    base, _, key = prev.models(fit)
    torch.manual_seed(seed)
    net = guide.Guide()
    net.inherit(base)
    net = net.to(device="cuda", memory_format=torch.channels_last).train()
    teacher = copy.deepcopy(net).requires_grad_(False).eval()
    # The extra output channels are not used to condition the old axes.
    strata = torch.tensor(groups, device="cuda")
    offsets = strata.cumsum(0) - strata
    scale = torch.stack([x.square().mean((0, 1, 2)).sqrt().clamp_min(0.055) for x in replay[1].split(groups)])
    weights = scale.repeat_interleave(BATCH // 9, 0)[:, None]
    spec = dict(
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(__file__).with_name("omni_v12_" + k + ".py"))
            for k in ("way_guide", "path_test", "branch_fit", "scope_cache", "coherence", "control")
        },
        keys=prev.KEYS,
        fit=fit,
        parent=key["parent"],
        seed=seed,
        source=data.PARENT,
        inputs=index,
        groups=groups,
        names=data.SOURCES,
        scale=scale.tolist(),
        steps=STEPS,
        batch=BATCH,
        params=sum(p.numel() for p in net.parameters()),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        protocol="One checkpoint per fit. All nine sources get equal replay. Image, target and five earlier commands, no task embedding. Predict the next four-command latent using the actual commands or just the requested goal. At test time, rank a line of nine proposals by forecast distance to the proposed waypoint, penalizing predicted deviation from the direct plan. Compare the identical checkpoint under direct, local waypoint, terminal ranking and goal suppression. Use three commands, replay, reject any ordinary loss or mismatch. No tuning on held-out tasks.",
    )
    save_json(dest / "plan.json", spec)
    lock = file_digest(dest / "plan.json")
    slow = list(net.encoder.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": slow},
            {"params": [p for k, p in net.named_parameters() if not k.startswith("encoder.")]},
        ],
        lr=0.00025,
        weight_decay=0.012,
        fused=True,
    )
    tic = time.monotonic()
    stats = 0.0
    ids = []
    curves = []
    for i in range(1, STEPS + 1):
        gain = min(1, i / 240) * (0.07 + 0.93 * math.cos(0.5 * math.pi * i / STEPS) ** 2)
        for group, lr in zip(opt.param_groups, [0.00008, 0.00028], strict=True):
            group["lr"] = gain * lr
        rgb, h, u, m, actions = sample(replay, offsets, strata)
        ids.append(actions.int())
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, values = objective(net, rgb, h, u, m, weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(teacher.parameters()), list(net.parameters()), max(0.007, 8 / (i + 8)))
        stats = stats + values
        if i % 200 == 0:
            report = (stats / 200).tolist()
            assert np.isfinite(report).all()
            curves.append(dict(i=i, measure=report, seconds=time.monotonic() - tic))
            print(fit, i, np.round(report[:7], 5), round(curves[-1]["seconds"], 1), flush=True)
            stats = 0.0
    draw = torch.stack(ids).cpu()
    guide.core.atomic_save(final, dict(state=teacher.cpu().state_dict(), plan=lock))
    save_json(
        dest / "score.json",
        dict(
            plan=lock,
            sha=file_digest(final),
            draw=hashlib.sha256(draw.numpy().tobytes()).hexdigest(),
            curves=curves,
            peak=torch.cuda.max_memory_allocated(),
            seconds=time.monotonic() - tic,
        ),
    )
    print("saved", fit, file_digest(final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", type=int, nargs="+", choices=FITS, default=FITS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.32)
    torch.backends.cudnn.allow_tf32 = True
    replay, groups, index = data.replay()
    assert len(groups) == 9 and sum(groups) == 14658
    assert read(data.OUT / "plan.json")["inputs"] == index
    for fit in args.fit:
        train(fit, replay, groups, index)
