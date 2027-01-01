"""Infer intermediate latent landmarks from two images and recent commands.

A straight line from one observation to another often leaves the manifold of
reachable states. Fit a residual bridge in the frozen joint representation.
Its gradients come from true intermediate observations and recovered commands,
without state, simulator calls, task ID, or contact annotations.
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
from . import omni_v12_integral as base
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_integral_eval import get_model
from .omni_v12_pfi_split import OUT, SEEDS
from .omni_v12_shared_rgb import CFG, TASKS
from .omni_v12_trajectory import data, sample

ROOT = OUT.parent / "via"
MODES = ["waypoints"]
UPDATES = 2400
SNAPSHOTS = [1200, 2400]
BATCH = 96


def attach(net):
    d = CFG["dim"]
    net.bridge = core.mlp(3 * d + 25, 4 * d, 768)
    return net


def build(mode):
    assert mode in MODES
    return attach(base.build("integral"))


def endpoints(z, g):
    t = torch.arange(1, 5, device=z.device, dtype=z.dtype)[None, :, None] / 5
    return torch.lerp(z[:, None], g[:, None], t)


def via(net, z, g, h, flat=False):
    straight = endpoints(z, g)
    if flat:
        return F.layer_norm(straight, (z.size(-1),))
    x = torch.cat([z, g, g - z, 3 * h.flatten(1)], -1)
    residual = net.bridge(x).float().reshape_as(straight)
    return F.layer_norm(straight + residual, (z.size(-1),))


def loss(net, x, cmd, mode):
    with torch.no_grad():
        z = net.encoder(x.flatten(0, 1)).reshape(len(x), 6, -1)
    pred = via(net, z[:, 0], z[:, -1], cmd[:, 0])
    seq = torch.cat([z[:, :1], pred, z[:, 5:]], 1)
    # A bridge should support the same commands as a recording, including
    # its final approach. All inverse calls share the original frozen weights.
    h = cmd[:, :5].flatten(0, 1)

    def decode(states):
        return net.commands(states[:, :-1].flatten(0, 1), states[:, 1:].flatten(0, 1), h)

    actual = decode(z)
    guess = decode(seq)
    inv = base.cost(guess, actual, "integral")
    logged = base.cost(guess, cmd[:, 1:].flatten(0, 1), "integral")
    with torch.autocast("cuda", enabled=False):
        target = z[:, 1:5]
        d = 1.0 - F.cosine_similarity(pred, target, dim=-1)
        gap = 1.0 - F.cosine_similarity(z[:, 0], z[:, 5], dim=-1)
        weight = (0.08 + gap).rsqrt().clamp(0.6, 3.0)
        rel = (d.mean(1) * weight).mean()
        current = z[:, :1]
        motion = F.cosine_similarity(pred - current, target - current, dim=-1)
        heading = ((1 - motion) * gap[:, None].clamp(max=0.25)).mean()
        flat = 1.0 - F.cosine_similarity(endpoints(z[:, 0], z[:, -1]), target, dim=-1)
        total = rel + 0.16 * heading + 0.23 * inv + 0.14 * logged
    stats = torch.cat([torch.stack([total, inv, logged, heading]), (flat - d).reshape(4, -1).mean(1)])
    return total, stats.detach()


def manifest(seed, mode, net, cert):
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
        parent=cert,
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        source=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(__file__).with_name(f"omni_v12_{k}.py"))
            for k in [
                "trajectory",
                "integral_eval",
                "integral",
                "shared_rgb",
                "control",
                "coherence",
                "hjepa_clean",
                "pfi_direct",
                "pfi_split",
            ]
        },
        panels={k: file_digest(OUT / k / "panels.json") for k in TASKS},
        params=sum(p.numel() for p in net.parameters()),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        plan="All four replay sources, 24 episodes each per batch. Fit four intermediate latent waypoints conditioned on the same two endpoints and command history. Freeze the parent encoder, transition and inverse. Evaluate the ordered bridge, straight line, reversed path and predictive guard.",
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
    net, cert = get_model(seed, "integral", 9600)
    net = attach(net.requires_grad_(False)).cuda()
    root, lock = manifest(seed, mode, net, cert)
    opt = torch.optim.AdamW(net.bridge.parameters(), lr=0.00049, weight_decay=0.012, fused=True)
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
        step = min(1.0, i / 100) * (0.07 + 0.93 * math.cos(math.pi * 0.5 * i / UPDATES) ** 2)
        for group in opt.param_groups:
            group["lr"] = 0.00049 * step
        x = sample(replay, net, rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            val, stats = loss(net, *x, mode)
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        with torch.no_grad():
            decay = min(0.993, i / (i + 8.0))
            torch._foreach_lerp_(list(ema.bridge.parameters()), list(net.bridge.parameters()), 1.0 - decay)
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
    p.add_argument("--fit", choices=SEEDS, nargs="+", type=int, default=[3072])
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.11)
    torch.backends.cudnn.allow_tf32 = True
    replay = [data(t) for t in TASKS]
    for s in a.fit:
        for m in a.mode:
            train(replay, m, s)
