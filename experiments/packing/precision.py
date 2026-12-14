"""Release precision on a fresh stream of 32-object layouts.

The grader and the controller independently consume the observed state.
The grader's sites are never provided to a policy or to the stop rule.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import column_study, columns, dense, finish, layouts, rebuild, trial, withdraw
from . import protocol as p

LOCK = Path("benchmarks/packing/precision.json")
ROOT = p.ROOT / "precision"
ARM_NAMES = ("raised", "inspect", "graph", "affine")
NEW_SEED = 7810413
N = 32
LIMIT = layouts.LIMIT[N]
STAGE = len(trial.STAGES)
SPLIT = "precision"
BATCH = dense.BATCH


@contextmanager
def stream():
    """Add just one seed to the original generator in each isolated worker."""
    p.check(SPLIT not in layouts.SALT and NEW_SEED not in layouts.SALT.values(), "Reused split")
    layouts.SALT[SPLIT] = NEW_SEED
    try:
        yield
    finally:
        del layouts.SALT[SPLIT]


def spec():
    old = withdraw.verify()
    projection = column_study.verify()

    def seeds(split):
        cells = []
        for j, f in enumerate(layouts.FAMILIES):
            for i in range(100):
                seed = np.random.SeedSequence([layouts.SALT[split], N, j, i]).spawn(2)[1]
                cells.append(int(seed.generate_state(1)[0]))
        return cells

    past = set().union(*(seeds(split) for split in layouts.SALT))
    with stream():
        fresh = seeds(SPLIT)
    p.check(not past.intersection(fresh) and len(set(fresh)) == 400, "Reset overlap")
    return dict(
        arms=list(ARM_NAMES),
        seed=NEW_SEED,
        stream=p.key(np.asarray(fresh, dtype="<u4")),
        n=N,
        cap=LIMIT,
        batch=BATCH,
        earlier=old,
        projection=projection,
        script=p.digest(__file__),
        logic={
            name: p.digest(m.__file__) for name, m in (("finish", finish), ("rebuild", rebuild))
        },
        primary=["precise", "graph", "raised"],
        secondary=["inspect", "affine"],
    )


def verify():
    p.check(spec() == json.loads(LOCK.read_text()), "Changed comparison")
    return p.digest(LOCK)


def model_name(arm):
    p.check(arm in ARM_NAMES, "Bad policy")
    return "affine" if arm == "affine" else "fiber"


def policy(arm):
    from .transport import Transport

    cls = rebuild.controller(Transport) if arm in ("graph", "affine") else Transport
    return finish.Inspect(cls(N, model_name(arm)), LIMIT, arm != "raised")


def target(g, arm):
    return g.copy() if arm == "raised" else columns.scaled(g)


def episode(env, family, i, arm, model=None, tape=None, split=SPLIT):
    x, g, sites, seed = layouts.start(env, N, family, i, split)
    orig = x.copy()
    request = target(g, arm)
    if model is not None:
        model.reset()
    actions = []
    choice = []
    samples = []
    wait = hit = 0
    for t in range(LIMIT):
        if model is None:
            p.check(t < len(tape), "Short tape")
            a, k, b, m = tape[t]
            a = a.copy()
            if k == STAGE:
                if not wait:
                    p.check(
                        t > 0 and dense.ready(x, request, trial.STAGES[choice[-1][0]]),
                        "Unjustified declaration",
                    )
                wait += 1
                p.check(np.array_equal(a, dense.quiet()), "Movement during quiet period")
            else:
                p.check(not wait, "Resumed motion")
        elif wait or dense.ready(x, request, model.stage):
            k, b, m = STAGE, model.block, model.grasp_misses
            wait += 1
            a = dense.quiet()
        else:
            a = np.clip(model(x.copy(), request.copy()), -1, 1).astype(np.float32)
            k, b, m = trial.STAGES.index(model.stage), model.block, model.grasp_misses
        x, success, stop = p.step(env, a)
        error = dense.errors(x, sites).max()
        p.check(stop == success and success == (error <= 0.04), "Different grading rule")
        if success and not hit:
            hit = t + 1
        actions.append(a)
        choice.append((k, b, m))
        samples.append((error, 0.1 * x[14], x[17]))
        if wait == layouts.QUIET:
            break
    if model is None:
        p.check(len(actions) == len(tape), "Long tape")
    return dict(
        initial=orig,
        goal=g,
        request=request,
        scoring=sites,
        seed=seed,
        first=hit,
        end=x,
        length=len(actions),
        misses=m,
        wait=wait,
        actions=np.stack(actions),
        selection=np.asarray(choice, np.int32),
        metrics=np.asarray(samples, np.float32),
        **dense.settle(samples, wait),
    )


def paths(family, block, arm):
    stem = ROOT / arm / f"{family}_{block}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json"), stem.with_suffix(".replay")


def check(d, family, block, arm):
    dense.check_rows(d, N, family, block, model_name(arm), SPLIT)
    for g, q in zip(d["goal"], d["request"], strict=True):
        np.testing.assert_array_equal(q, target(g, arm))


def read(key):
    f, j, arm = key
    path, receipt, _ = paths(*key)
    meta = json.loads(receipt.read_text())
    p.check(
        meta["key"] == list(key)
        and meta["data"] == p.digest(path)
        and meta["design"] == p.digest(LOCK),
        "Invalid receipt",
    )
    with np.load(path, allow_pickle=False) as z:
        data = dict(z)
    with stream():
        check(data, f, j, arm)
    p.check(meta["starts"] == trial.identities(data), "Different start")
    return data, meta


def replay(env, d, f, j, arm):
    tapes = zip(
        *(trial.split_arrays(d, k, "length") for k in ("actions", "selection")), strict=True
    )
    rows = []
    with stream():
        for i, (a, s) in enumerate(tapes):
            tape = [(u, *v) for u, v in zip(a, s, strict=True)]
            rows.append(episode(env, f, j * BATCH + i, arm, tape=tape))
    for k, v in dense.pack(rows).items():
        np.testing.assert_array_equal(v, d[k], err_msg=k)
    return dict(
        actions=p.key(d["actions"]),
        metrics=p.key(d["metrics"]),
        length=int(d["length"].sum()),
        end=p.key(d["end"]),
    )


def worker(job):
    f, j, arm, recheck = job
    key = f, j, arm
    if not hasattr(worker, "env"):
        worker.env = layouts.make(N)
        worker.policies = {}
    env = worker.env
    path, receipt, audit = paths(*key)
    if receipt.exists():
        d, meta = read(key)
    else:
        p.check(not recheck, "Missing run")
        if arm not in worker.policies:
            worker.policies[arm] = policy(arm)
        ctrl = worker.policies[arm]
        with stream():
            d = dense.pack([episode(env, f, j * BATCH + i, arm, ctrl) for i in range(BATCH)])
            check(d, f, j, arm)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as h:
            np.savez_compressed(h, **d)
        tmp.replace(path)
        meta = dict(
            key=list(key),
            design=p.digest(LOCK),
            data=p.digest(path),
            starts=trial.identities(d),
            weight=ctrl.base.weight_sha,
        )
        tmp.write_text(json.dumps(meta, indent=2) + "\n")
        tmp.replace(receipt)
    if recheck and not audit.exists():
        result = replay(env, d, f, j, arm)
        result["receipt"] = p.digest(receipt)
        tmp = audit.with_suffix(".writing")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(audit)
    return (
        *key,
        int((d["first"] > 0).sum()),
        int(d["settled"].sum()),
        int(d["precise"].sum()),
        int(d["length"].sum()),
    )


def run():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("operation", choices=("lock", "run", "replay"))
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--blocks", type=int, nargs="+", choices=range(10), default=list(range(10)))
    a.add_argument(
        "--families", nargs="+", choices=layouts.FAMILIES, default=list(layouts.FAMILIES)
    )
    a.add_argument("--arms", nargs="+", choices=ARM_NAMES, default=list(ARM_NAMES))
    cfg = a.parse_args()
    if cfg.operation == "lock":
        p.check(not ROOT.exists(), "Evaluation exists")
        with LOCK.open("x") as fp:
            fp.write(json.dumps(spec(), indent=2) + "\n")
        print(verify())
        return
    verify()
    cells = [
        (f, j, m, cfg.operation == "replay")
        for j in cfg.blocks
        for f in cfg.families
        for m in cfg.arms
    ]
    p.check(len(set(cells)) == len(cells), "Duplicate group")
    start = time.monotonic()
    with multiprocessing.get_context("forkserver").Pool(cfg.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(worker, cells), 1):
            print(
                f"{i}/{len(cells)}",
                cfg.operation,
                *row,
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    run()
