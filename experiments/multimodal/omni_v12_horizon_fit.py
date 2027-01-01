"""Combine all seven sources. Compare ordered goals to the joint objective."""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_broad_replay as cache
from . import omni_v12_horizon_model as score
from .omni_v12_cache import file_digest, save_json

base = cache.order
read = cache.f.read
OUT = base.OUT.parent / "horizon_fit"
SEEDS = base.SEEDS
BATCH = 84
STEPS = base.STEPS
KINDS = ["order", "paired"]


def load():
    (z, u, mask), groups, reg = base.source.source()
    assert reg == read(base.source.OUT / "plan.json")["records"]
    items = [[z], [u], [mask]]
    plan = cache.OUT / "plan.json"
    assert read(plan)["parent"] == file_digest(base.OUT / "plan.json") and read(plan)["code"] == file_digest(
        Path(cache.__file__)
    )
    extra = {}
    for t, views in cache.INPUTS.items():
        n = 0
        for view in views:
            key = t + "_" + view
            data = cache.CACHE / (key + ".npy")
            doc = cache.OUT / (key + ".json")
            spec = read(doc)
            assert spec["plan"] == file_digest(plan) and file_digest(data) == spec["sha"]
            extra[key] = file_digest(doc)
            x = torch.from_numpy(np.load(data, allow_pickle=False))
            a = torch.tensor([r["actions"] for r in spec["rows"]], dtype=torch.float32)
            assert x.shape == (384, 11, 256, 256) and x.dtype == torch.float16 and len(a) == len(x)
            mask = torch.zeros(len(a), 8)
            mask[:, : a.size(-1)] = 1.0
            a = torch.nn.functional.pad(a, (0, 8 - a.size(-1))).clamp(-1, 1)
            for parts, v in zip(items, (x, a, mask), strict=True):
                parts.append(v.cuda())
            n += len(a)
        groups.append(n)
    assert groups == [384] * 4 + [536, 768, 384]
    return [torch.cat(v) for v in items], groups, extra


@torch.no_grad()
def negatives(world, z, u, masks):
    start = time.monotonic()
    g = torch.Generator(device=z.device).manual_seed(62900017)
    n = len(z)
    # For each possible third frame in a sampled triple, generate one
    # true and three distinct alternative command-block indices.
    first = torch.arange(1, 10, device=z.device)[None, :, None].expand(n, -1, -1)
    perm = torch.rand(n, 9, 10, generator=g, device=z.device)
    perm.scatter_(2, first, 2.0)
    indices = torch.cat([first, perm.argsort(2)[:, :, :3]], -1)
    ids = torch.arange(n * 9 * 4, device=z.device)
    blocks = []
    for r in ids.split(256):
        i = r // 36
        t = (r // 4) % 9
        k = indices[i, t, r % 4]
        x = z[i, t + 1].float()
        y = z[i, t + 2].float()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            a, b = world.step_twin(x, torch.zeros_like(x), u[i, k], masks[i])
        forecast = torch.nn.functional.layer_norm(0.5 * (a.float() + b.float()), (256,))
        blocks.append((forecast - y).square().mean(-1))
    result = torch.cat(blocks).reshape(n, 9, 4, 256)
    assert result.isfinite().all()
    print("forecasts", len(ids), round(time.monotonic() - start, 2), flush=True)
    return result


def train(z, groups, seed, kind, errors):
    torch.manual_seed(seed)
    model = score.ordinal.Ordinal().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.00085, weight_decay=0.025, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    trace = []
    starts = torch.tensor([sum(groups[:i]) for i in range(len(groups))], device=z.device)
    count = torch.tensor(groups, device=z.device)
    assert BATCH % len(groups) == 0
    tic = time.monotonic()
    for step in range(1, STEPS + 1):
        draw = torch.rand(BATCH // len(groups), len(groups), device=z.device)
        idx = (starts + (draw * count).long()).flatten()
        # Three different ordered times from one trajectory. No goal-completion
        # flags, rewards, simulator coordinates or held-out sequences.
        a, b, g = torch.rand(BATCH, 11, device=z.device).argsort(1)[:, :3].sort(1).values.T
        goal = z[idx, g].float()
        early = (z[idx, a].float() - goal).square().mean(-1)
        late = (z[idx, b].float() - goal).square().mean(-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            w = model(goal)
        error = score.objective(w, early, late, errors[idx, g - 2], kind)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            with torch.no_grad():
                pair = score.ordinal.gap(w, early, late)
                original = score.ordinal.gap(torch.ones_like(w), early, late)
                stat = [
                    step,
                    float(error.detach()),
                    float(pair.mean()),
                    float(original.mean()),
                    float(w.std()),
                    time.monotonic() - tic,
                ]
                trace.append(stat)
                print(seed, step, *[round(x, 4) for x in stat[1:]], flush=True)
    return model.cpu().eval().requires_grad_(False), trace


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.26)
    cache.f.seed(8435)
    OUT.mkdir(exist_ok=True, parents=True)
    data, groups, extra = load()
    net, _ = cache.clips.get.load()
    path = OUT / "plan.json"
    spec = dict(
        model=cache.clips.get.WEIGHT,
        method=file_digest(Path(score.__file__)),
        ordinal=file_digest(Path(score.ordinal.__file__)),
        code=file_digest(Path(__file__)),
        source=file_digest(cache.OUT / "plan.json"),
        records=extra,
        groups=groups,
        seeds=SEEDS,
        kinds=KINDS,
        steps=STEPS,
        batch=BATCH,
        draw=62900017,
        criterion="Two methods with identical seven-source sampling and initial weights for each training seed. Four commands scored at each target from a triple. All alternatives come from the same clip. No task inputs. No evaluation reads. The added alternative-matching and retention losses are the only treatment. Report chronological order and six-way retrieval on the same complete panels. No adoption on a regression.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    errors = negatives(net.world, *data)
    z = data[0]
    for kind in KINDS:
        (OUT / kind).mkdir(exist_ok=True)
        for seed in SEEDS:
            ck = OUT / kind / f"seed_{seed}.pt"
            report = ck.with_suffix(".json")
            if report.exists():
                r = read(report)
                assert r["plan"] == lock and r["sha"] == file_digest(ck)
                continue
            assert not ck.exists()
            model, trace = train(z, groups, seed, kind, errors)
            tmp = ck.with_suffix(".tmp")
            torch.save(dict(plan=lock, seed=seed, method=kind, state=model.state_dict()), tmp)
            tmp.rename(ck)
            save_json(
                report,
                dict(
                    plan=lock,
                    seed=seed,
                    method=kind,
                    sha=file_digest(ck),
                    params=sum(p.numel() for p in model.parameters()),
                    trace=trace,
                    peak=torch.cuda.max_memory_allocated(),
                ),
            )


if __name__ == "__main__":
    run()
