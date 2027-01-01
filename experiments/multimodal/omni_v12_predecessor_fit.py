"""Fit an isolated shared reverse network on frozen replay features."""

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa import omni_v5

from . import omni_v12_foundation_eval as f
from . import omni_v12_predecessor as method
from . import omni_v12_predecessor_inputs as cache
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = cache.OUT.parent / "predecessor_fit"
ROOT = Path("models/multimodal/v12_predecessor")
SEEDS = [42, 3072, 3073]
BATCH = 40
STEPS = 1200


def source():
    parent = cache.OUT / "plan.json"
    spec = f.read(parent)
    assert spec["code"] == file_digest(Path(cache.__file__)) and spec["model"] == get.WEIGHT
    records = {}
    zs = []
    us = []
    ms = []
    groups = []
    for t in spec["domains"]:
        meta = cache.OUT / f"{t}.json"
        clip = cache.pool.OUT / f"{t}.json"
        npy = cache.ROOT / f"{t}.npy"
        raw = f.read(meta)
        assert raw["plan"] == file_digest(parent) and raw["sha"] == file_digest(npy)
        assert file_digest(clip) == spec["clips"][t]
        rows = f.read(clip)["rows"]
        if t.startswith("droid"):
            assert max(x["episode"] for x in rows) < 68
        n = len(rows)
        u = torch.tensor([x["actions"] for x in rows], dtype=torch.float32)
        assert u.shape[:3] == (n, 10, 4) and u.isfinite().all() and 1 <= u.shape[-1] <= 8
        z = torch.from_numpy(np.load(npy, allow_pickle=False))
        assert z.dtype == torch.float16 and z.shape == (n, 11, 256, 256)
        zs.append(z)
        ms.append(F.pad(torch.ones(n, u.size(-1)), (0, 8 - u.size(-1))))
        us.append(F.pad(u, (0, 8 - u.size(-1))).clamp(-1, 1))
        if t == "droid2":
            groups[-1] += n
        else:
            groups.append(n)
        records[t] = dict(n=n, meta=file_digest(meta), clips=file_digest(clip))
    assert groups == [384, 384, 384, 384, 536]
    return [torch.cat(data).cuda() for data in (zs, us, ms)], groups, records


def train(original, data, groups, seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    net = copy.deepcopy(original).train().requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=7.0e-5, weight_decay=0.015, fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=7.0e-6)
    gen = torch.Generator(device="cuda").manual_seed(4721 + seed)
    offsets = np.cumsum([0] + groups[:-1]).tolist()

    def random_index(n, k=BATCH):
        return torch.randint(n, (k,), device="cuda", generator=gen)

    assert BATCH % len(groups) == 0
    running = torch.zeros(4, device="cuda")
    trace = []
    tic = time.monotonic()
    for i in range(1, STEPS + 1):
        idx = torch.cat(
            [b + random_index(n, BATCH // len(groups)) for b, n in zip(offsets, groups, strict=True)]
        )
        t = random_index(10)
        wrong = (t + 1 + random_index(9)) % 10
        seen = random_index(2).bool()
        right, velocity, left, u, neg, mask = method.training_pairs(*data, idx, t, wrong, seen)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = method.step(
                net, right.repeat(2, 1, 1), velocity.repeat(2, 1, 1), torch.cat([u, neg]), mask.repeat(2, 1)
            )
        loss, info = method.objective(right, left, *z.chunk(2), u, neg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        running += info
        if i == 1 or i % 100 == 0:
            v = (running / (1 if i == 1 else 99 if i == 100 else 100)).tolist()
            running.zero_()
            assert np.isfinite(v).all()
            trace.append(dict(step=i, seconds=time.monotonic() - tic, loss_match_copy_other=v))
            print(seed, i, round(trace[-1]["seconds"], 1), [round(x, 4) for x in v], flush=True)
    return net.cpu().eval().requires_grad_(False), trace


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.35)
    f.seed(8435)
    OUT.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    data, groups, records = source()
    assert file_digest(get.BASE) == get.WEIGHT
    raw = torch.load(get.BASE, map_location="cpu", weights_only=True)
    parent = omni_v5.OmniV5Module(omni_v5.OmniV5Config(**raw["omni5_config"]))
    parent.load_state_dict(raw["omni5_state"], strict=True)
    original = parent.world.cuda().eval().requires_grad_(False)
    del raw, parent
    plan = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        model=get.WEIGHT,
        inputs=file_digest(cache.OUT / "plan.json"),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                predecessor=method, predecessor_inputs=cache, omni_v5=omni_v5, recourse_eval=get
            ).items()
        },
        groups=groups,
        records=records,
        seeds=SEEDS,
        batch=BATCH,
        steps=STEPS,
        criterion="Same frozen encoder and forward dynamics in all tasks. Train a separate shared copy of the dynamics as a conditional reverse estimator. Both views of the real training set form one source. Weight each source equally. Four-command blocks, matched and same-window negative. No further training on any evaluation logs. Report all seeds at the fixed final step. No modification to published or parent weights.",
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for seed in SEEDS:
        ck = ROOT / f"seed_{seed}.pt"
        record = OUT / f"seed_{seed}.json"
        if record.exists():
            assert f.read(record)["sha"] == file_digest(ck) and f.read(record)["plan"] == lock
            continue
        assert not ck.exists()
        model, trace = train(original, data, groups, seed)
        tmp = ck.with_suffix(".tmp")
        torch.save(dict(plan=lock, seed=seed, state=model.state_dict()), tmp)
        tmp.rename(ck)
        save_json(
            record,
            dict(
                seed=seed,
                plan=lock,
                sha=file_digest(ck),
                params=sum(p.numel() for p in model.parameters()),
                trace=trace,
                peak=torch.cuda.max_memory_allocated(),
            ),
        )
        del model
    assert file_digest(get.BASE) == get.WEIGHT


if __name__ == "__main__":
    run()
