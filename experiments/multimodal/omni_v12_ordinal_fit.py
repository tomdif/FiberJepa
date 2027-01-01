"""Fit a frozen goal-weight proposal entirely from training replay."""

import time
from pathlib import Path

import torch

from . import omni_v12_ordinal as method
from . import omni_v12_predecessor_fit as source
from .omni_v12_cache import file_digest, save_json

OUT = source.OUT.parent / "ordinal_fit"
SEEDS = source.SEEDS
STEPS = 1400
BATCH = 80


def train(z, groups, seed):
    torch.manual_seed(seed)
    model = method.Ordinal().cuda()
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
        error = method.loss(w, early, late)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            with torch.no_grad():
                pair = method.gap(w, early, late)
                original = method.gap(torch.ones_like(w), early, late)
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
    torch.cuda.set_per_process_memory_fraction(0.18)
    source.f.seed(8435)
    OUT.mkdir(exist_ok=True, parents=True)
    data, groups, records = source.source()
    parent = source.OUT / "plan.json"
    check = source.f.read(parent)
    assert check["groups"] == groups and check["records"] == records
    assert file_digest(Path(source.__file__)) == check["code"]
    assert file_digest(Path(source.cache.__file__)) == check["modules"]["predecessor_inputs"]
    assert check["model"] == source.get.WEIGHT
    plan = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        method=file_digest(Path(method.__file__)),
        parent=file_digest(parent),
        model=check["model"],
        groups=groups,
        seeds=SEEDS,
        steps=STEPS,
        batch=BATCH,
        criterion="Train three shared goal-only maps with frame order within single clips. Equal draws by source. No evaluation features or control scores. Save only the fixed final step. Compare within clip ordering to the original distance and spatially shifted control. Test the same map in control with no task-specific settings, report regressions.",
    )
    if plan.exists():
        assert source.f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for s in SEEDS:
        ck = OUT / f"seed_{s}.pt"
        out = ck.with_suffix(".json")
        if out.exists():
            assert source.f.read(out)["plan"] == lock and file_digest(ck) == source.f.read(out)["sha"]
            continue
        assert not ck.exists()
        model, trace = train(data[0], groups, s)
        tmp = ck.with_suffix(".tmp")
        torch.save(dict(plan=lock, seed=s, state=model.state_dict()), tmp)
        tmp.rename(ck)
        save_json(
            out,
            dict(
                seed=s,
                plan=lock,
                sha=file_digest(ck),
                params=sum(p.numel() for p in model.parameters()),
                trace=trace,
                peak=torch.cuda.max_memory_allocated(),
            ),
        )


if __name__ == "__main__":
    run()
