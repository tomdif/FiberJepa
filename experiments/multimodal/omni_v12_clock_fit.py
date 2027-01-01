"""Train two common direct policies on identical demonstrations.
The additional teacher loss is available during training only.
"""

import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v12_clock_data as cache
from .omni_v12_cache import file_digest, save_json

policy = cache.policy
read = cache.training.read
OUT = cache.OUT.parent / "clock_fit"
SEEDS = [42, 3072, 3073]
BATCH = 224
STEPS = 1800
KINDS = ["recorded", "predicted"]


def load():
    path = cache.OUT / "plan.json"
    spec = read(path)
    assert spec["code"] == file_digest(Path(cache.__file__)) and spec["policy"] == file_digest(
        Path(policy.__file__)
    )
    assert spec["model"] == cache.training.cache.clips.get.WEIGHT
    assert spec["groups"] == [384, 384, 384, 384, 536, 768, 384]
    weights = []
    sources = []
    records = []
    for number, total in enumerate(spec["groups"]):
        doc = cache.OUT / f"group_{number}.json"
        f = cache.DEST / f"group_{number}.npz"
        info = read(doc)
        assert info["plan"] == file_digest(path) and info["sha"] == file_digest(f)
        records.append(file_digest(doc))
        with np.load(f, allow_pickle=False) as data:
            items = [torch.as_tensor(data[k]) for k in ("x", "bank", "label", "cost")]
            assert all(len(v) == info["samples"] == 8 * total for v in items)
            weights.append(len(items[0]))
            sources.append(items)
    return [torch.cat(column, 0).cuda() for column in zip(*sources)], weights, records, spec


def fit(data, groups, kind, seed):
    torch.manual_seed(seed)
    head = policy.Chooser().cuda()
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
        x, command, label, cost = [v[idx] for v in data]
        logits = head(x)
        score = policy.loss(logits, command, label, cost, kind)
        opt.zero_grad(set_to_none=True)
        score.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == 1:
            with torch.no_grad():
                q = policy.mix(logits, command)
                rmse = lambda z: float((z - label).square().mean().sqrt())
                info = [
                    step,
                    float(score),
                    rmse(q),
                    rmse(command[:, 10]),
                    float(logits.softmax(-1).amax(-1).mean()),
                    time.monotonic() - tic,
                ]
                events.append(info)
                print(kind, seed, step, *[round(v, 5) for v in info[1:]], flush=True)
    return head.eval().cpu().requires_grad_(False), events


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.10)
    cache.training.cache.f.seed(8435)
    data, groups, records, spec = load()
    plan = OUT / "plan.json"
    OUT.mkdir(parents=True, exist_ok=True)
    book = dict(
        parent=file_digest(cache.OUT / "plan.json"),
        model=spec["model"],
        records=records,
        groups=groups,
        steps=STEPS,
        batch=BATCH,
        kinds=KINDS,
        seeds=SEEDS,
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        criterion="Equal training rows and identical minibatches, seed and initialization across methods. Freeze all checkpoints at 1800. Select the first seed 42 for an initial four-domain behavior screen of both methods versus unmodified deterministic flow from command one. Compare successes and losses at 25 and 50. The predicted variant is primary. Remaining seeds support follow-up testing with no selection.",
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
