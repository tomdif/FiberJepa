"""Shared RGB policy across four domains, with one transition and one inverse.
Compare prediction of the next image representation with learning to rank
commands by the motion they cause. No task identifier enters the network.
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
from .omni_v12_pfi_direct import restricted
from .omni_v12_pfi_split import OUT, SEEDS, register

TASKS = ["cube", "pusht", "tworoom", "reacher"]
ROOT = OUT.parent / "shared_rgb"
CFG = dict(axes=5, chunk=5, history=5, dim=256, visual="coherence")
BATCH = 128
UPDATES = 9600
SNAPSHOTS = [1200, 3600, 6600, 9600]
MODES = ["motion", "ordinary", "scramble"]


def pad(u):
    return F.pad(u, (0, 5 - u.size(-1)))


def candidates(action, group):
    # Distractors are drawn from other episodes within the same minibatch
    # stratum. Ordering never supplies a task token to the network.
    w = action.unflatten(0, (-1, group))
    return torch.stack([w.roll(i, dims=1).flatten(0, 1) for i in [0, 3, 11, 17]], 1)


def data(task):
    folder = (
        Path("/dev/shm/omni_v12_" + task)
        if task in ["pusht", "cube"]
        else Path("scratch/v12_additional") / task
    )
    panel, valid = register(task)
    f = OUT.parent / task / "index.json"
    meta = read(f)
    assert read(folder / "progress.json") == dict(
        split=file_digest(f), processed=len(meta["splits"]["train"])
    )
    x, u = [np.load(folder / (k + ".npy"), mmap_mode="r") for k in ("rgb", "actions")]
    if "lengths" in meta:
        n = np.array(meta["lengths"])
        assert n.min() > 30 and n.sum() == len(x) == len(u)
        segments = (n.cumsum() - n, n)
    else:
        assert x.shape[:2] == (4400, 201) and u.shape[:2] == (4400, 200)
        segments = None
    assert x.shape[-3:] == (112, 112, 3) and len(panel["train"]) == len(valid)
    return restricted(core.batch, valid), (x, u), segments


def sample(replay, net, rng, batch=BATCH):
    assert batch % 4 == 0
    draws = []
    for fn, cache, layout in replay:
        a, h, u, y = fn(cache, rng, net, batch // 4, "cpu", 30, 0.45, 0.07, layout)
        draws.append((a, pad(h), pad(u), pad(y)))
    return [torch.cat(v).cuda(non_blocking=True) for v in zip(*draws, strict=True)]


def action_cost(a, b):
    # Equal weight per sequence, with the same five command dimensions.
    return F.smooth_l1_loss(a, b, beta=0.11) + 0.55 * F.smooth_l1_loss(a.mean(1), b.mean(1), beta=0.09)


def contrast(net, z, past, cmd, future, goal, method):
    base = F.normalize(z.detach(), dim=-1)
    actual = F.normalize(goal.detach(), dim=-1)
    label = F.normalize(actual - base, dim=-1)
    bank = candidates(cmd, len(z) // 4)
    if method == "scramble":
        bank = bank.roll(1, 1)
    repeat = lambda x: x[:, None].expand(-1, 4, *x.shape[1:]).flatten(0, 1)
    out = net.next_state(repeat(z), bank.flatten(0, 1), repeat(past)).view(len(z), 4, -1)
    response = F.normalize(F.normalize(out, dim=-1) - base[:, None], dim=-1)
    logits = (response * label[:, None]).sum(-1) / 0.14
    score = F.cross_entropy(logits, torch.zeros(len(z), device=z.device, dtype=torch.long))
    # The batch contrast on absolute features alone can be solved by
    # recognizing scenery. Here the starting image never changes.
    movement = F.normalize(F.normalize(future, dim=-1) - base, dim=-1)
    heading = 1.0 - (movement * label).sum(-1).mean()
    return score, heading, (logits.argmax(1) == 0).float().mean()


def loss(net, pixels, past, u, y, mode):
    shape = (len(pixels), 1, 1, 1, 3)
    gain = torch.empty(shape, device=pixels.device).uniform_(0.97, 1.03)
    bias = torch.empty(shape, device=pixels.device).uniform_(-2.0, 2.0)
    pixels = (pixels * gain + bias).clamp_(0.0, 255.0)
    a, b, g = net.encoder(pixels.flatten(0, 1)).reshape(len(pixels), 3, -1).unbind(1)
    control = net.commands(a, g, past)
    near = net.commands(a, b, past)
    step = net.next_state(a, u, past)
    inv = action_cost(control, y) + 0.35 * action_cost(near, u)
    with torch.autocast("cuda", enabled=False):
        sim = F.normalize(step, dim=-1) @ F.normalize(b.detach(), dim=-1).T
        match = (
            1 - sim.diag().mean() + 0.10 * F.cross_entropy(sim / 0.07, torch.arange(len(a), device=a.device))
        )
        spread = F.relu(0.50 - a.std(0, unbiased=False)).mean()
    score, heading, acc = contrast(net, a, past, u, step, b, mode)
    total = inv + 0.25 * (match + 0.1 * spread)
    if mode != "ordinary":
        total = total + 0.055 * score + 0.075 * heading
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
            for k in ["control", "coherence", "hjepa_clean", "pfi_direct", "pfi_split"]
        },
        panels={k: file_digest(OUT / k / "panels.json") for k in TASKS},
        params=sum(p.numel() for p in net.parameters()),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        plan="Equal 32-example minibatches per task, one shared encoder, predictor and inverse. No task prompt. Last three action dimensions zero-padded on two-axis tasks. Compare motion, ordinary and mismatched controls. Development snapshots on seed one, unseen draws separately.",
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
    net = core.DirectJEPA(**CFG).to("cuda", memory_format=torch.channels_last)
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
