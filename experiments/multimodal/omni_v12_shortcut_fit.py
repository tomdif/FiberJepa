"""Teach a shared visual policy to approach recorded goals sooner.

Compare the same two-block targets before and after shortening the route
by gradient descent. Both students reuse the identical binary training mask.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_shortcut as teacher
from .omni_v12_cache import file_digest, save_json

original = teacher.original
cache = original.cache
policy = original.policy
read = original.read
OUT = original.OUT.parent / "shortcut_fit"
SEEDS = original.SEEDS
STEPS = original.STEPS
BATCH = original.BATCH
KINDS = ["short", "polished"]


def load():
    parent = teacher.OUT / "plan.json"
    plan = read(parent)
    assert plan["code"] == file_digest(Path(teacher.__file__)) and plan["parent"] == file_digest(
        original.OUT / "plan.json"
    )
    data, groups, records, spec, digest = original.load()
    assert digest == read(original.OUT / "plan.json")["spatial"] and groups == [8 * x for x in plan["groups"]]
    blocks = []
    hashes = []
    for i, total in enumerate(groups):
        row = teacher.OUT / f"group_{i}.json"
        r = read(row)
        src = teacher.DEST / f"group_{i}.npz"
        assert r["sha"] == file_digest(src) and r["plan"] == file_digest(parent) and r["source"] == records[i]
        with np.load(src, allow_pickle=False) as t:
            labels = [torch.tensor(t[k]) for k in ("enabled", "root", "optimized")]
            assert len(labels[0]) == total
            blocks.append(labels)
        hashes.append(file_digest(row))
    enabled, root, optimized = [torch.cat(v).cuda() for v in zip(*blocks, strict=True)]
    label = data[2]
    targets = {
        k: torch.where(enabled[:, None, None], src[:, 0], label)
        for k, src in zip(KINDS, [root, optimized], strict=True)
    }
    return [data, targets], groups, hashes, spec, digest


def fit(data, groups, kind, seed):
    torch.manual_seed(seed)
    head = policy.Innovation().cuda()
    (x, bank, _, mask, spatial), targets = data
    label = targets[kind]
    features, options = policy.assemble(x, bank, spatial, "transport")
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.015, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    n = len(groups)
    starts = torch.tensor([sum(groups[:i]) for i in range(n)], device="cuda")
    size = torch.tensor(groups, device="cuda")
    assert BATCH % n == 0
    events = []
    tic = time.monotonic()
    for step in range(1, STEPS + 1):
        choice = torch.rand(BATCH // n, n, device="cuda")
        idx = (starts + (choice * size).long()).flatten()
        command = options[idx]
        q, weights, _ = head(features[idx], command, mask[idx])
        target = label[idx]
        score = policy.loss(q, target)
        opt.zero_grad(set_to_none=True)
        score.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == 1:
            with torch.no_grad():
                rmse = lambda z: float((z - target).square().mean().sqrt())
                info = [
                    step,
                    float(score),
                    rmse(q),
                    rmse(command[:, 10]),
                    float(weights.amax(-1).mean()),
                    time.monotonic() - tic,
                ]
                events.append(info)
                print(kind, seed, step, *[round(v, 5) for v in info[1:]], flush=True)
    return head.eval().cpu().requires_grad_(False), events


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.28)
    cache.training.cache.f.seed(8435)
    data, groups, records, spec, digest = load()
    plan = OUT / "plan.json"
    OUT.mkdir(parents=True, exist_ok=True)
    book = dict(
        parent=file_digest(teacher.OUT / "plan.json"),
        spatial=digest,
        previous=file_digest(Path(original.__file__)),
        model=spec["model"],
        records=records,
        groups=groups,
        steps=STEPS,
        batch=BATCH,
        kinds=KINDS,
        seeds=SEEDS,
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        criterion="All six fits fixed at 1800 steps, first fit 42 in control. On accepted training rows substitute two-block zero-noise flow or its optimized command, otherwise train on recordings. All use identical spatial and action input features as Transport. Test against the recording-only Transport and against the raw two-block target student on internal 32..47 with 25/50 deadlines. Also report changes relative to original direct actor. One regression or unresolved pair blocks adoption.",
    )
    if plan.exists():
        assert read(plan) == book
    else:
        save_json(plan, book)
    lock = file_digest(plan)
    for kind in KINDS:
        folder = OUT / kind
        folder.mkdir(exist_ok=True)
        for seed in SEEDS:
            ck = folder / f"seed_{seed}.pt"
            info = ck.with_suffix(".json")
            if info.exists():
                assert read(info)["plan"] == lock and file_digest(ck) == read(info)["sha"]
                continue
            assert not ck.exists()
            model, events = fit(data, groups, kind, seed)
            tmp = ck.with_suffix(".tmp")
            torch.save(dict(plan=lock, kind=kind, seed=seed, state=model.state_dict()), tmp)
            tmp.rename(ck)
            save_json(
                info,
                dict(
                    plan=lock,
                    seed=seed,
                    kind=kind,
                    sha=file_digest(ck),
                    params=sum(p.numel() for p in model.parameters()),
                    events=events,
                ),
            )


if __name__ == "__main__":
    run()
