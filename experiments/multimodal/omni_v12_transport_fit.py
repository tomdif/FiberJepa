"""Fit a residual policy with or without patch displacement.

Reuse exact previous clock training proposals, images, offsets and resets.
Keep data sampling, steps and objective fixed across the two arms.
"""

import hashlib
import time
from pathlib import Path

import torch

from . import omni_v12_clock_fit as previous
from . import omni_v12_transport_policy as policy
from .omni_v12_cache import file_digest, save_json

cache = previous.cache
read = previous.read
OUT = previous.OUT.parent / "transport_fit"
BATCH = previous.BATCH
STEPS = previous.STEPS
SEEDS = previous.SEEDS
KINDS = ["memory", "transport"]


@torch.no_grad()
def load():
    (x, bank, label, _), groups, records, spec = previous.load()
    (z, u, m), counts, extra = cache.training.load()
    assert (
        groups == [cache.STARTS * c for c in counts]
        and extra == read(cache.training.OUT / "plan.json")["records"]
    )
    assert records == read(previous.OUT / "plan.json")["records"] and spec["policy"] == file_digest(
        Path(policy.prior.__file__)
    )
    prev = []
    advance = []
    for j in range(len(groups)):
        row = read(cache.OUT / f"group_{j}.json")
        prev.extend(row["cold"])
        advance.extend(row["frames"])
    ds = torch.tensor(advance, device=z.device)
    cold = torch.tensor(prev, device=z.device)
    n = len(ds)
    ix = torch.arange(n, device=z.device)
    case = ix // cache.STARTS
    t = ix % cache.STARTS
    old = torch.where(cold, t, t - 1)
    assert old.min() >= 0 and torch.equal(u[case, t], label)
    assert torch.equal(-bank[:, 18].flip(1), u[case, old].masked_fill(cold[:, None, None], 0))
    table = []
    for i in ix.split(128):
        v = case[i]
        here = z[v, t[i]].float()
        goal = z[v, t[i] + ds[i]].float()
        past = z[v, old[i]].float()
        table.append(policy.describe(past, here, goal))
    spatial = torch.cat(table)
    assert spatial.shape == (n, policy.FEATURES) and spatial.isfinite().all()
    assert not spatial[cold, : policy.FEATURES // 2].abs().max() > 0.0001
    digest = hashlib.sha256(spatial.cpu().numpy().tobytes()).hexdigest()
    return [x, bank, label, m[case], spatial], groups, records, spec, digest


def fit(data, groups, kind, seed):
    torch.manual_seed(seed)
    head = policy.Innovation().cuda()
    x, bank, label, mask, spatial = data
    features, options = policy.assemble(x, bank, spatial, kind)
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
        parent=file_digest(previous.OUT / "plan.json"),
        spatial=digest,
        previous=file_digest(Path(previous.__file__)),
        model=spec["model"],
        records=records,
        groups=groups,
        steps=STEPS,
        batch=BATCH,
        kinds=KINDS,
        seeds=SEEDS,
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        criterion="Use identical seven-source data and command loss for 1800 steps, 224 per batch. Each arm gets the full flow menu, previous and hold, plus a bounded residual. Only transport has centered visual displacement. Compare all six frozen fits on all 14 recording panels with the original previous, direct and imitation controls, paired and mismatched goals. Single prespecified fit 42 for control development, from the first command under common configuration in four domains. Report 25 and 50. No prior successful case may regress.",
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
