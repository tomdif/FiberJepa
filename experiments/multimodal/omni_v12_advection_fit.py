"""Fit a common full patch predictor with and without a paired intervention loss."""

import time
from pathlib import Path

import torch

from . import omni_v12_advection as policy
from . import omni_v12_horizon_fit as base
from .omni_v12_cache import file_digest, save_json

OUT = base.OUT.parent / "advection_fit"
read = base.read
BATCH = 56
KINDS = ["forecast", "matched"]
STEPS = 2400
SEEDS = [42, 3072, 3073]


def sample(z, u, mask, starts, size):
    # Draw two different transitions from the same clip. Hide history
    # half the time. No goal, camera, domain or trajectory ID enters the model.
    n = len(size)
    assert BATCH % n == 0
    r = torch.rand(BATCH // n, n, device=z.device)
    i = (starts + (r * size).long()).flatten()[:, None]
    t = torch.rand(BATCH, 10, device=z.device).argsort()[:, :2]
    reset = (t == 0) | (torch.rand(BATCH, 2, device=z.device) < 0.5)
    x = z[i, t].float()
    v = (x - z[i, (t - 1).clamp_min(0)].float()).masked_fill(reset[:, :, None, None], 0.0)
    y = z[i, t + 1].float()
    acts = u[i, t]
    commands = torch.cat([acts, acts.flip(1)], 1)
    axes = mask[i].expand(-1, 4, -1)
    return x, v, y, commands, axes


def fit(data, groups, kind, seed):
    torch.manual_seed(seed)
    head = policy.Dynamics().cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.0006, weight_decay=0.015, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    size = torch.tensor(groups, device="cuda")
    starts = size.cumsum(0) - size
    events = []
    tic = time.monotonic()
    for step in range(1, STEPS + 1):
        z, v, y, u, axes = sample(*data, starts, size)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = head(
                z.repeat(1, 2, 1, 1).flatten(0, 1),
                v.repeat(1, 2, 1, 1).flatten(0, 1),
                u.flatten(0, 1),
                axes.flatten(0, 1),
            )
        loss, ratio, acc = policy.objective(kind, z, y, pred.reshape(BATCH, 4, 256, 256))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 200 == 0:
            row = [
                step,
                float(loss.detach()),
                float(ratio.detach()),
                float(acc.detach()),
                time.monotonic() - tic,
            ]
            events.append(row)
            print(kind, seed, step, *[round(v, 5) for v in row[1:]], flush=True)
    return head.eval().cpu().requires_grad_(False), events


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.30)
    base.cache.f.seed(8435)
    data, groups, records = base.load()
    parent = base.OUT / "plan.json"
    prev = read(parent)
    assert (
        prev["records"] == records
        and prev["groups"] == groups
        and prev["code"] == file_digest(Path(base.__file__))
    )
    plan = OUT / "plan.json"
    OUT.mkdir(parents=True, exist_ok=True)
    book = dict(
        parent=file_digest(parent),
        model=prev["model"],
        records=records,
        groups=groups,
        steps=STEPS,
        batch=BATCH,
        kinds=KINDS,
        seeds=SEEDS,
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        criterion="Seven shared sources. Identical initialization, minibatches and forward calls per seed. Each batch contains 56 pairs from common clips evaluated with the real and swapped control. Primary test is the matched objective with the historical conservative rule, otherwise retain v10. Compare one-step raw patch MSE, improvement against copying and six-way action recovery across all existing 14 panels with no velocity. Report both always-on heads and previous transition input separately. Count paired regressions by source. Never use query outcomes for switching.",
    )
    if plan.exists():
        assert read(plan) == book
    else:
        save_json(plan, book)
    lock = file_digest(plan)
    print("sealed", lock, flush=True)
    for seed in SEEDS:
        for kind in KINDS:
            folder = OUT / kind
            folder.mkdir(exist_ok=True)
            ck = folder / f"seed_{seed}.pt"
            info = ck.with_suffix(".json")
            if info.exists():
                assert read(info)["plan"] == lock and file_digest(ck) == read(info)["sha"]
                continue
            assert not ck.exists()
            head, events = fit(data, groups, kind, seed)
            tmp = ck.with_suffix(".tmp")
            torch.save(dict(plan=lock, kind=kind, seed=seed, state=head.state_dict()), tmp)
            tmp.rename(ck)
            save_json(
                info,
                dict(
                    plan=lock,
                    seed=seed,
                    kind=kind,
                    sha=file_digest(ck),
                    params=sum(p.numel() for p in head.parameters()),
                    events=events,
                ),
            )


if __name__ == "__main__":
    run()
