"""Procedural full scrambles with a visible completion declaration and settling check."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

from . import layouts as scenes
from . import protocol as p
from . import trial

LOCK = Path("benchmarks/packing/dense.json")
ROOT = p.ROOT / "large"
METHODS = ("fiber", "affine")
BATCH = 10


def plan():
    return dict(
        primary="settled_40mm",
        sizes=list(scenes.SIZES),
        families=list(scenes.FAMILIES),
        limits={str(k): v for k, v in scenes.LIMIT.items()},
        salt=scenes.SALT,
        per_group=BATCH,
        methods=list(METHODS),
        prior=trial.verify(),
        code={
            k: p.digest(k)
            for k in ("experiments/packing/layouts.py", "experiments/packing/dense.py")
        },
    )


def verify():
    p.check(json.loads(LOCK.read_text()) == plan(), "Changed large-case protocol")
    return p.digest(LOCK)


def paths(n, family, block, method, split):
    root = ROOT / split / method / f"cube{n}" / f"{family}_{block}"
    return root.with_suffix(".npz"), root.with_suffix(".json"), root.with_suffix(".replay")


def errors(x, scoring):
    return np.linalg.norm(0.1 * p.positions(x) + [0.425, 0.0, 0.0] - scoring, axis=1)


def ready(x, g, stage):
    # This is a controller-side stop rule. Only the ordinary observations,
    # the requested goals and controller phase may enter the decision.
    return stage == "observe" and x[14] > 1.2 and p.errors(x, g).max() < 0.022


def quiet():
    return np.array([0, 0, 0, 0, -0.45], np.float32)


def settle(last, waited):
    # max error, hand height and scaled finger closure
    v = np.asarray(last[-scenes.HOLD :])
    complete = waited == scenes.QUIET and len(v) == scenes.HOLD
    clear = bool(complete and (v[:, 1] > 0.12).all() and (v[:, 2] < 0.2).all())
    return dict(
        clear=clear,
        settled=bool(clear and (v[:, 0] <= 0.04).all()),
        precise=bool(clear and (v[:, 0] <= 0.01).all()),
    )


def episode(env, n, family, i, split, model=None, tape=None):
    x, g, scoring, seed = scenes.start(env, n, family, i, split)
    initial = x.copy()
    if model is not None:
        model.reset()
    commands = []
    selected = []
    observations = []
    wait = 0
    hit = 0
    missed = 0
    for j in range(scenes.LIMIT[n]):
        if model is None:
            a, k, b, m = tape[j]
            if k == len(trial.STAGES):
                if not wait:
                    p.check(ready(x, g, trial.STAGES[selected[-1][0]]), "Unjustified declaration")
                wait += 1
                p.check(np.array_equal(a, quiet()), "Nonquiet action")
            else:
                p.check(not wait, "Action after declaration")
        elif wait or ready(x, g, model.stage):
            a = quiet()
            k, b, m = len(trial.STAGES), model.block, model.grasp_misses
            wait += 1
        else:
            a = np.clip(model(x.copy(), g.copy()), -1, 1).astype(np.float32)
            k, b, m = trial.STAGES.index(model.stage), model.block, model.grasp_misses
        x, success, stop = p.step(env, a)
        p.check(stop == success, "Early termination")
        d = errors(x, scoring)
        p.check(success == (d.max() <= 0.04), "Scoring target mismatch")
        if success and not hit:
            hit = j + 1
        commands.append(a)
        selected.append((k, b, m))
        observations.append((d.max(), 0.1 * x[14], x[17]))
        missed = m
        if wait == scenes.QUIET:
            break
    status = settle(observations, wait)
    return dict(
        initial=initial,
        goal=g,
        scoring=scoring,
        seed=seed,
        first=hit,
        end=x,
        length=len(commands),
        misses=missed,
        wait=wait,
        actions=np.stack(commands),
        selection=np.asarray(selected, np.int32),
        metrics=np.asarray(observations, np.float32),
        **status,
    )


def pack(rows):
    return {
        k: (np.concatenate if k in ("actions", "selection", "metrics") else np.stack)(
            [r[k] for r in rows]
        )
        for k in rows[0]
    }


def check_rows(d, n, family, block, method, split):
    p.check(
        d["seed"].tolist()
        == [scenes.layout(n, family, block * BATCH + i, split)[1] for i in range(BATCH)],
        "Reset stream changed",
    )
    p.check(method in METHODS and all(np.isfinite(x).all() for x in d.values()), "Invalid data")
    total = d["length"].sum()
    p.check(
        d["actions"].shape == (total, 5)
        and d["selection"].shape == d["metrics"].shape == (total, 3),
        "Missing command",
    )
    p.check(
        d["actions"].dtype == np.float32
        and abs(d["actions"]).max() <= 1
        and d["selection"].min() >= 0,
        "Bad commands",
    )
    p.check((d["selection"][:, :2] <= [len(trial.STAGES), n - 1]).all(), "Bad stage or object")
    p.check(
        d["initial"].shape == d["end"].shape == (BATCH, 19 + 9 * n)
        and d["goal"].shape == d["scoring"].shape == (BATCH, n, 3),
        "Bad scene record",
    )
    p.check(
        (d["length"] > 0).all()
        and (d["length"] <= scenes.LIMIT[n]).all()
        and ((d["wait"] == scenes.QUIET) | (d["length"] == scenes.LIMIT[n])).all(),
        "Budget overrun",
    )
    p.check(
        (d["first"] <= d["length"]).all()
        and (d["first"] >= 0).all()
        and (~d["precise"] | d["settled"]).all()
        and (~d["settled"] | (d["first"] > 0)).all(),
        "Inconsistent success",
    )
    for i, h in enumerate(trial.split_arrays(d, "metrics", "length")):
        p.check(errors(d["initial"][i], d["scoring"][i]).min() > 0.04, "An object starts at goal")
        v = d["first"][i]
        p.check(
            not (h[: v - 1 if v else len(h), 0] < 0.04 - 1e-7).any()
            and (not v or h[v - 1, 0] <= 0.04 + 1e-7),
            "Wrong first hit",
        )
        p.check(
            np.isclose(h[-1, 0], errors(d["end"][i], d["scoring"][i]).max(), atol=1e-7),
            "Terminal state",
        )
        if min(np.abs(h[-scenes.HOLD :, 0, None] - np.array([0.01, 0.04])).ravel()) > 1e-7:
            for name, val in settle(h, d["wait"][i]).items():
                p.check(d[name][i] == val, "Wrong settled score")


def read(args):
    path, receipt, _ = paths(*args)
    meta = json.loads(receipt.read_text())
    p.check(
        meta["key"] == list(args)
        and meta["design"] == p.digest(LOCK)
        and meta["data"] == p.digest(path),
        "Bad receipt",
    )
    with np.load(path, allow_pickle=False) as z:
        d = dict(z)
    check_rows(d, *args)
    p.check(meta["starts"] == trial.identities(d), "Changed resets")
    return d, meta


def replay(env, d, args):
    n, f, block, _, split = args
    rows = []
    cuts = trial.split_arrays
    for i, (a, b) in enumerate(
        zip(cuts(d, "actions", "length"), cuts(d, "selection", "length"), strict=True)
    ):
        tape = [(u, *s) for u, s in zip(a, b, strict=True)]
        rows.append(episode(env, n, f, block * BATCH + i, split, tape=tape))
    for k, v in pack(rows).items():
        np.testing.assert_array_equal(d[k], v, err_msg=k)
    return dict(
        actions=p.key(d["actions"]),
        metrics=p.key(d["metrics"]),
        length=int(d["length"].sum()),
        end=p.key(d["end"]),
    )


def worker(job):
    args, check = job
    n, family, block, method, split = args
    path, receipt, audit = paths(*args)
    if (audit if check else receipt).exists():
        d, meta = read(args)
        return *args, "existing", int(d["settled"].sum())
    if not hasattr(worker, "cache"):
        worker.cache = {}
    if n not in worker.cache:
        worker.cache[n] = scenes.make(n)
    env = worker.cache[n]
    if check:
        d, meta = read(args)
        record = replay(env, d, args)
        record["receipt"] = p.digest(receipt)
        dest = audit
    else:
        policy = trial.build(method, n)
        d = pack([episode(env, n, family, block * BATCH + i, split, policy) for i in range(BATCH)])
        check_rows(d, *args)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as fp:
            np.savez_compressed(fp, **d)
        tmp.replace(path)
        record = dict(
            data=p.digest(path),
            key=list(args),
            design=p.digest(LOCK),
            starts=trial.identities(d),
            weight=policy.weight_sha,
        )
        dest = receipt
    temp = dest.with_suffix(".writing")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(dest)
    return (
        *args,
        "replay" if check else "run",
        int((d["first"] > 0).sum()),
        int(d["settled"].sum()),
        int(d["precise"].sum()),
        int(d["length"].sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["lock", "run", "replay"])
    parser.add_argument("--split", choices=scenes.SALT, default="reserve")
    parser.add_argument(
        "--sizes", nargs="+", choices=scenes.SIZES, type=int, default=list(reversed(scenes.SIZES))
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--families", nargs="+", choices=scenes.FAMILIES, default=scenes.FAMILIES)
    parser.add_argument("--blocks", nargs="+", choices=range(10), type=int, default=list(range(10)))
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if a.operation == "lock":
        with LOCK.open("x") as f:
            f.write(json.dumps(plan(), indent=2) + "\n")
        print(verify())
        return
    verify()
    jobs = [
        ((n, f, b, m, a.split), a.operation == "replay")
        for n in a.sizes
        for b in a.blocks
        for f in a.families
        for m in a.methods
    ]
    p.check(len(set(jobs)) == len(jobs), "Duplicate argument")
    start = time.monotonic()
    with multiprocessing.get_context("forkserver").Pool(processes=a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, jobs), 1):
            print(f"{i}/{len(jobs)}", *r, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
