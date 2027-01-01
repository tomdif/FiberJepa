"""Shared action-conditioned trajectory correction. A prediction should
remain useful when used as the input to the next decision. Fit five-step
chunks unrolled across a full observation interval. Freeze the visual and
inverse networks and use the latter to measure lost control information.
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
from .omni_v12_shared_rgb import CFG, TASKS, pad

ROOT = OUT.parent / "trajectory"
MODES = ["use", "chain", "teacher"]
UPDATES = 2400
SNAPSHOTS = [1200, 2400]
BATCH = 96


def build(mode):
    return base.build("integral")


def data(task):
    _, cache, layout = base.data(task)
    panel = read(OUT / task / "panels.json")
    index = read(OUT.parent / task / "index.json")["splits"]["train"]
    active = set(panel["train"])
    valid = np.array([j for j, i in enumerate(index) if i in active])
    assert [index[j] for j in valid] == panel["train"]
    if layout is None:
        n, k = cache[0].shape[:2]
        layout = np.arange(n) * k, np.full(n, k)
        assert cache[1].shape[1] == k - 1
    return cache, layout, valid


def draw(pool, rng, batch):
    (x, u), (offsets, lengths), valid = pool
    ids = rng.choice(valid, batch)
    t = rng.integers(0, lengths[ids] - 25)
    ticks = t[:, None] + np.arange(0, 26, 5)
    commands = t[:, None] + np.arange(-5, 25)
    if x.ndim == 5:
        img = x[ids[:, None], ticks]
        action = u[ids[:, None], commands.clip(min=0)]
    else:
        origin = offsets[ids, None]
        img = x[origin + ticks]
        action = u[origin + commands.clip(min=0)]
    action[commands < 0] = 0.0
    action[rng.random(batch) < 0.45, :5] = 0.0
    return torch.from_numpy(img), pad(torch.from_numpy(action))


def sample(replay, net, rng):
    frames, actions = zip(*(draw(d, rng, BATCH // 4) for d in replay))
    x = torch.cat(frames).cuda()
    cmd = torch.cat(actions).cuda().reshape(BATCH, 6, 5, 5)
    return x, cmd


def loss(net, x, cmd, mode):
    with torch.no_grad():
        z = net.encoder(x.flatten(0, 1)).reshape(len(x), 6, -1)
    now = z[:, 0]
    trajectory = []
    for i in range(5):
        start = z[:, i] if mode == "teacher" else now
        now = net.next_state(start, cmd[:, i + 1], cmd[:, i])
        trajectory.append(now)
    future = torch.stack(trajectory, 1)
    distance = 1.0 - F.cosine_similarity(future, z[:, 1:], dim=2)
    before = torch.cat([z[:, :1], future[:, :-1]], 1)
    # Frozen inverse measures whether two latents result in the same
    # control decision for the same future. The original is the teacher.
    target = z[:, -1:].expand(-1, 5, -1).flatten(0, 1)
    incoming = cmd[:, :5].flatten(0, 1)
    observed = z[:, :5].flatten(0, 1)
    with torch.no_grad():
        actual = net.commands(observed, target, incoming)
        near = net.commands(observed, z[:, 1:].flatten(0, 1), incoming)
    a = net.commands(before.flatten(0, 1), target, incoming)
    b = net.commands(before.flatten(0, 1), future.flatten(0, 1), incoming)
    aux = base.cost(a, actual, "integral") + 0.5 * base.cost(b, near, "integral")
    total = distance.mean() + 0.35 * distance[:, 0].mean()
    if mode == "use":
        total = total + 0.23 * aux
    details = distance[:, -1].reshape(4, -1).mean(1)
    return total, torch.cat([torch.stack([total, aux, distance[:, 0].mean()]), details]).detach()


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
        plan="Fit only the transition. Equal 24 trajectories per source. Compare teacher-forced prediction, recurrent prediction, and preservation of inverse actions. Same checkpoint for every domain.",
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
    net = net.cuda().requires_grad_(False)
    net.predict.requires_grad_(True)
    root, lock = manifest(seed, mode, net, cert)
    opt = torch.optim.AdamW(net.predict.parameters(), lr=0.00028, weight_decay=0.012, fused=True)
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
            group["lr"] = 0.00028 * step
        x = sample(replay, net, rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            val, stats = loss(net, *x, mode)
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        with torch.no_grad():
            decay = min(0.993, i / (i + 8.0))
            torch._foreach_lerp_(list(ema.predict.parameters()), list(net.predict.parameters()), 1.0 - decay)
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
