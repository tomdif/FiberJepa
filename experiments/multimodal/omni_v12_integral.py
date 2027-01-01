"""A shared model with per-image normalization, local negatives and
integrated-action prediction. All heads see images and command history only.
"""

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import omni_v12_control as core
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_split import OUT, SEEDS
from .omni_v12_shared_rgb import BATCH, CFG, SNAPSHOTS, TASKS, UPDATES, contrast, data, sample

ROOT = OUT.parent / "integral"
MODES = ["integral", "norm", "local"]


def build(mode):
    net = core.DirectJEPA(**CFG)
    if mode != "local":

        def replace(layer):
            for k, child in layer.named_children():
                if isinstance(child, torch.nn.BatchNorm2d):
                    setattr(layer, k, torch.nn.GroupNorm(8, child.num_features))
                else:
                    replace(child)

        replace(net.encoder)
    return net


def strata(x):
    return x.unflatten(0, (len(TASKS), -1))


def cost(a, b, mode):
    if mode == "norm":
        return F.smooth_l1_loss(a, b, beta=0.11) + 0.55 * F.smooth_l1_loss(a.mean(1), b.mean(1), beta=0.09)
    # Divide by RMS on active coordinates only. The weighting is a
    # training property of replay groups and is never a policy input.
    x, y = strata(a), strata(b)
    scale = y.square().mean((1, 2), keepdim=True).sqrt().clamp_min(0.055)
    active = (y.abs().amax((1, 2), keepdim=True) > 0).float()
    w = active / active.mean(3, keepdim=True).clamp_min(0.2)
    local = F.smooth_l1_loss(x / scale, y / scale, beta=0.33, reduction="none")
    summed = F.smooth_l1_loss(
        x.mean(2, keepdim=True) / scale, y.mean(2, keepdim=True) / scale, beta=0.2, reduction="none"
    )
    return ((local + 0.9 * summed) * w).mean() * 0.22 + 0.08 * (x * (1 - active)).abs().mean()


def within(step, a, b):
    # Only contrast against other samples from the same replay.
    pred = F.normalize(strata(step.float()), dim=-1)
    target = F.normalize(strata(b.detach().float()), dim=-1)
    sim = pred @ target.transpose(-2, -1)
    labels = torch.arange(sim.shape[1], device=step.device).repeat(len(TASKS))
    match = 1 - sim.diagonal(dim1=1, dim2=2).mean() + 0.10 * F.cross_entropy(sim.flatten(0, 1) / 0.07, labels)
    # Explicitly keep visual variation inside each family of scenes.
    spread = F.relu(0.48 - strata(a.float()).std(1, unbiased=False)).mean()
    return match, spread


def loss(net, pixels, past, u, y, mode):
    shape = (len(pixels), 1, 1, 1, 3)
    gain = torch.empty(shape, device=pixels.device).uniform_(0.97, 1.03)
    bias = torch.empty(shape, device=pixels.device).uniform_(-2.0, 2.0)
    pixels = (pixels * gain + bias).clamp_(0.0, 255.0)
    a, b, g = net.encoder(pixels.flatten(0, 1)).reshape(len(pixels), 3, -1).unbind(1)
    control = net.commands(a, g, past)
    near = net.commands(a, b, past)
    step = net.next_state(a, u, past)

    inv = cost(control, y, mode) + 0.65 * cost(near, u, mode)
    with torch.autocast("cuda", enabled=False):
        match, spread = within(step, a, b)
    score, heading, acc = contrast(net, a, past, u, step, b, mode)
    total = inv + 0.25 * match + 0.10 * spread
    mae = (control - y).abs().view(4, -1).mean(1)
    return total, torch.cat([torch.stack([total, inv, match, score, heading, acc]), mae]).detach()


def manifest(seed, mode, net):
    f = ROOT / f"{mode}_{seed}"
    f.mkdir(exist_ok=True, parents=True)
    s = dict(
        fit=seed,
        mode=mode,
        tasks=TASKS,
        batch=BATCH,
        steps=UPDATES,
        snapshots=SNAPSHOTS,
        cfg=CFG,
        source=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(__file__).with_name(f"omni_v12_{k}.py"))
            for k in ["shared_rgb", "control", "coherence", "hjepa_clean", "pfi_direct", "pfi_split"]
        },
        panels={k: file_digest(OUT / k / "panels.json") for k in TASKS},
        params=sum(p.numel() for p in net.parameters()),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        plan="Equal 32-example minibatches per task, one shared encoder, predictor and inverse. No task prompt. Last three action dimensions zero-padded on two-axis tasks. Compare normalization and within-task action scaling. No change to inference inputs. Development snapshots on seed one, unseen draws separately.",
    )
    path = f / "plan.json"
    if path.exists():
        assert read(path) == s
    else:
        save_json(path, s)
    return f, file_digest(path)


def train(replay, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 409714)
    net = build(mode).to("cuda", memory_format=torch.channels_last)
    root, lock = manifest(seed, mode, net)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00072, weight_decay=0.012, fused=True)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    start = 0
    elapsed = 0.0
    resume = root / "resume.pt"
    if resume.exists():
        m = torch.load(resume, map_location="cpu", weights_only=False)
        assert m["plan"] == lock
        net.load_state_dict(m["net"])
        ema.load_state_dict(m["ema"])
        opt.load_state_dict(m["opt"])
        rng.bit_generator.state = m["numpy"]
        torch.cuda.set_rng_state(m["cuda"])
        start = m["step"]
        elapsed = m["seconds"]
        del m
    tic = time.monotonic()
    acc = 0.0
    for i in range(start + 1, UPDATES + 1):
        step = min(1.0, i / 400) * (0.07 + 0.93 * math.cos(math.pi * 0.5 * i / UPDATES) ** 2)
        for group in opt.param_groups:
            group["lr"] = 0.00072 * step
        x = sample(replay, net, rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            val, stats = loss(net, *x, mode)
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        with torch.no_grad():
            decay = min(0.993, i / (i + 8.0))
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1.0 - decay)
            for a, b in zip(ema.buffers(), net.buffers(), strict=True):
                a.copy_(b)
        acc = acc + stats
        if i % 150 == 0:
            report = (acc / 150).tolist()
            assert np.isfinite(report).all()
            acc = 0.0
            secs = elapsed + time.monotonic() - tic
            print(stamp(), mode, seed, i, np.round(report, 4), round(secs, 2), flush=True)
            if i % 600 == 0:
                core.atomic_save(
                    resume,
                    dict(
                        plan=lock,
                        step=i,
                        net=net.state_dict(),
                        ema=ema.state_dict(),
                        opt=opt.state_dict(),
                        numpy=rng.bit_generator.state,
                        cuda=torch.cuda.get_rng_state(),
                        seconds=secs,
                    ),
                )
            if i in SNAPSHOTS:
                target = root / f"ema_{i}.pt"
                assert not target.exists()
                core.atomic_save(target, dict(plan=lock, step=i, state=ema.state_dict()))
                save_json(
                    target.with_suffix(".json"),
                    dict(
                        plan=lock,
                        sha=file_digest(target),
                        steps=i,
                        seconds=secs,
                        peak=torch.cuda.max_memory_allocated(),
                        mean_last_150=report,
                    ),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--fit", choices=SEEDS, nargs="+", type=int, default=SEEDS)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.11)
    torch.backends.cudnn.allow_tf32 = True
    replay = [data(t) for t in TASKS]
    for s in a.fit:
        for m in a.mode:
            train(replay, m, s)
