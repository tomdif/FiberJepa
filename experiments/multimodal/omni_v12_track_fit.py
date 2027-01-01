"""Can a short open-loop loss improve prediction across all nine sources?

Each transition network starts from its corresponding matched seed. Compare
four steps fed their own predictions to four steps fed the recorded states,
using identical frames, commands and optimizer schedules in both conditions.
"""

import time
from pathlib import Path

import torch

from . import omni_v12_nine_eval as comparison
from .omni_v12_cache import file_digest, save_json

orig = comparison.training
policy = orig.policy
read = orig.read
OUT = orig.OUT.parent / "track_fit"
BATCH = 27
STEPS = 1200
KINDS = ["unroll", "observed"]
SEEDS = orig.SEEDS
H = 4


def sample(z, u, mask, starts, size):
    n = len(size)
    assert BATCH % n == 0
    i = (starts + (torch.rand(BATCH // n, n, device=z.device) * size).long()).flatten()[:, None, None]
    first = torch.randint(3, (BATCH, 1, 1), device=z.device)
    second = first + 4 + ((3 - first) * torch.rand(BATCH, 1, 1, device=z.device)).long()
    t = torch.cat([first, second], 1) + torch.arange(H, device=z.device)
    x = z[i, t].float()
    v = x - z[i, (t - 1).clamp_min(0)].float()
    hide = (t == 0) | (torch.rand(BATCH, 2, H, device=z.device) < 0.5)
    v = v.masked_fill(hide[..., None, None], 0.0)
    y = z[i, t + 1].float()
    a = u[i, t]
    return x, v, y, torch.cat([a, a.flip(1)], 1), mask[i.flatten()].repeat_interleave(4, 0)


def loss_for(head, kind, x, v, y, u, axes):
    assert kind in KINDS and u.size(2) == H
    total = 0.0
    terms = []
    for j in range(H):
        if j == 0 or kind == "observed":
            cur = x[:, :, j].repeat(1, 2, 1, 1).flatten(0, 1)
            vel = v[:, :, j].repeat(1, 2, 1, 1).flatten(0, 1)
            origin = j
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=cur.is_cuda):
            out = head(cur, vel, u[:, :, j].flatten(0, 1), axes)
        loss, ratio, acc = policy.objective(
            "matched", x[:, :, origin], y[:, :, j], out.view(len(x), 4, 256, 256)
        )
        terms.append(torch.stack([ratio.detach(), acc.detach()]))
        total = total + loss / H
        vel, cur = out - cur, out
    return total, torch.stack(terms)


def fit(data, groups, kind, seed, initial):
    torch.manual_seed(seed + 75101)
    head = policy.Dynamics().cuda()
    head.load_state_dict(initial.state_dict())
    opt = torch.optim.AdamW(head.parameters(), lr=0.00015, weight_decay=0.015, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS)
    size = torch.tensor(groups, device="cuda")
    starts = size.cumsum(0) - size
    events = []
    tic = time.monotonic()
    for step in range(1, STEPS + 1):
        batch = sample(*data, starts, size)
        opt.zero_grad(set_to_none=True)
        loss, terms = loss_for(head, kind, *batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 200 == 0:
            row = [step, float(loss.detach()), *terms[[0, -1]].flatten().tolist(), time.monotonic() - tic]
            events.append(row)
            print(kind, seed, step, *[round(v, 5) for v in row[1:]], flush=True)
    return head.eval().cpu().requires_grad_(False), events


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.30)
    comparison.f.seed(8435)
    data, groups, records = orig.load()
    prev = read(orig.OUT / "plan.json")
    assert (
        prev["groups"] == groups
        and prev["records"] == records
        and prev["policy"] == file_digest(Path(policy.__file__))
    )
    nets, weights = comparison.load()
    keep = {k: v for k, v in weights.items() if k.startswith("matched_")}
    plan = OUT / "plan.json"
    OUT.mkdir(parents=True, exist_ok=True)
    book = dict(
        parent=file_digest(orig.OUT / "plan.json"),
        initial=keep,
        model=prev["model"],
        groups=groups,
        steps=STEPS,
        batch=BATCH,
        horizon=H,
        kinds=KINDS,
        seeds=SEEDS,
        code=file_digest(Path(__file__)),
        reader=file_digest(Path(comparison.__file__)),
        policy=file_digest(Path(policy.__file__)),
        criterion="One four-block loss on two nonoverlapping windows from every clip. Compare feeding back predictions and recorded states with equal numbers of predictions. Both conditions include swapped commands. Retain all seeds. On all 25 known groups compare four-block recognition, endpoint errors, held actions and earlier one-step capability. Test the relative rule and a stricter counterpart requiring four previous wins over v10 when v10 is worse overall than copying. Primary is unroll with the stricter rule. No source-specific parameters or choices.",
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
            head, events = fit(data, groups, kind, seed, nets[f"matched_{seed}"])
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
