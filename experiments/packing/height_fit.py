"""Paired test of sampling directions equally after detecting vertical collapse."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from fiberjepa import coupling

from . import coupling_fit as base
from . import protocol as p
from . import reference

LOCK = reference.DIR / "height.json"
MODEL = Path("models/packing/height")
LOG = p.ROOT / "height"
SEEDS = tuple(range(1001, 1021))
RULES = ("natural", "equal")
ORIGINAL = (*range(18), 42, 3072)


def design():
    p.check(not set(SEEDS).intersection(ORIGINAL), "Need fresh seeds")
    return dict(
        sampler=p.digest(__file__),
        network=p.digest(coupling.__file__),
        parent=p.digest(base.__file__),
        seeds=list(SEEDS),
        conditions=list(base.MODES),
        samplers=list(RULES),
        steps=base.UPDATES,
        batch=base.BATCH,
        archives=[
            p.digest(reference.DIR.parent / "artifacts" / (k + ".json"))
            for k, _ in base.SETS.values()
        ],
        primary=["p95_mm", 10.0, "all_modes"],
    )


def verify():
    p.check(design() == json.loads(LOCK.read_text()), "Different protocol")
    return p.digest(LOCK)


def groups(x, y):
    direction = torch.sign(y[:, 2] - x[:, 2])
    return [(s == direction).nonzero().ravel() for s in (-1, 0, 1)]


def sample(ids, batch):
    if len(ids) != 3 or min(map(len, ids)) < 1 or batch <= 0 or batch % 3:
        raise ValueError("Expected three nonempty direction groups and a balanced batch")
    return torch.cat([g[torch.randint(len(g), (batch // 3,))] for g in ids])


def fit(data, mode, seed, steps):
    """Same training code as coupling_fit.fit, changing the batch indices only."""
    torch.manual_seed(seed)
    model = coupling.Coupling()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.001)
    x, a, n, y = data
    a = base.inputs(a, mode)
    target = coupling.embedding(y)
    log = []
    ids = groups(x, y)
    for k in range(steps):
        ix = sample(ids, base.BATCH)
        optim.param_groups[0]["lr"] = 0.0002 + 0.0038 * (0.5 + 0.5 * math.cos(math.pi * k / steps))
        out = model(x[ix], a[ix], n[ix])
        residual = 1000 * (coupling.embedding(out.pose) - target[ix])
        loss = (residual.square().sum(1) + 2.25).sqrt().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 20, error_if_nonfinite=True)
        optim.step()
        if (k + 1) % 128 == 0 or k + 1 == steps:
            log.append([k + 1, float(loss.detach())])
    return model.eval(), log


def run(sampler, seeds):
    lock = verify()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, source = base.dataset("train")
    dev, held = base.dataset("development")
    counts = list(map(len, groups(train.source, train.target)))
    p.check(counts == [563, 1659, 358], "Changed optical layers")
    for seed in seeds:
        for mode in base.MODES:
            for rule in sampler:
                prefix = base.name(mode, seed)
                file = MODEL / rule / (prefix + ".pt")
                log = LOG / rule / (prefix + ".json")
                file.parent.mkdir(parents=True, exist_ok=True)
                log.parent.mkdir(parents=True, exist_ok=True)
                if log.exists():
                    p.check(
                        json.loads(log.read_text())["digest"] == p.digest(file), "Partial output"
                    )
                    continue
                method = base.fit if rule == "natural" else fit
                net, trace = method(train, mode, seed, base.UPDATES)
                record = dict(
                    format="fiber-coupling-v1",
                    source=source,
                    seed=seed,
                    mode=mode,
                    sampler=rule,
                    lock=lock,
                    groups=counts,
                    steps=base.UPDATES,
                    batch=base.BATCH,
                    torch_version=str(torch.__version__),
                    code=p.digest(__file__),
                    module=p.digest(coupling.__file__),
                    parameters=sum(q.numel() for q in net.parameters()),
                )
                with file.open("xb") as f:
                    torch.save(dict(record, weights=net.state_dict()), f)
                info = dict(
                    record,
                    digest=p.digest(file),
                    trace=trace,
                    development=held,
                    scores=base.diagnostics(net, dev, mode),
                )
                log.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
                print(rule, prefix, info["scores"]["learned"], flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("lock", "fit"))
    q.add_argument("--sampler", nargs="+", choices=RULES, default=RULES)
    q.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = q.parse_args()
    if args.op == "lock":
        p.check(not LOG.exists() and not MODEL.exists(), "Already started")
        with LOCK.open("x") as f:
            json.dump(design(), f, indent=2)
            f.write("\n")
        print(verify())
    else:
        run(args.sampler, args.seeds)
