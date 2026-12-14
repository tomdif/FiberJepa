"""A registered check on unseen native tower starts and a separate noisy-goal panel."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np

from . import protocol as p
from . import supports, trial

LOCK = Path("benchmarks/packing/supports.json")
ROOT = p.ROOT / "supports"
N = 4
TASK = 5
BATCH = 10
BLOCKS = {"native": 100, "noise": 40}
ARMS = ("fixed", "earlier")
SEED = 5184381


def design():
    rng = np.random.default_rng(SEED)
    count = sum(BLOCKS.values()) * BATCH
    keys = rng.choice(2**32, count, replace=False)
    original = {p.seed_for(g, TASK, i) for g in p.GROUPS for i in range(10)}
    p.check(not original.intersection(keys), "Already observed")
    offset = np.r_[
        np.zeros(BATCH * BLOCKS["native"]), rng.uniform(-0.032, 0.032, BATCH * BLOCKS["noise"])
    ]
    # Preserve the exact original float64 draws, including platform-specific
    # final-bit differences in uniform scaling on ARM and x86.
    frozen = json.loads(LOCK.with_name("support_stream.json").read_text())
    np.testing.assert_array_equal(keys, frozen["seed"])
    exact = np.asarray(frozen["offset"], dtype="<f8")
    np.testing.assert_allclose(offset, exact, atol=1e-17, rtol=0)
    p.check(
        p.key(keys, exact) == "4be798cf99ef0884c02ae5a021915ebc27a970de1296d15a12bb0a681258f501",
        "Unregistered stream",
    )
    return keys, exact


def spec():
    return dict(
        code=p.digest(__file__),
        policy=p.digest(supports.__file__),
        base=trial.verify(),
        seed=SEED,
        stream=p.key(*design()),
        arms=list(ARMS),
        blocks=BLOCKS,
        group=BATCH,
        cubes=N,
        task=TASK,
    )


def verify():
    p.check(json.loads(LOCK.read_text()) == spec(), "Design drift")
    return p.digest(LOCK)


def paths(panel, block, arm):
    path = ROOT / arm / f"{panel}_{block}"
    return (path.with_suffix(".npz"), path.with_suffix(".json"), path.with_suffix(".replay"))


def inputs(panel, block):
    start = BATCH * (block + (BLOCKS["native"] if panel == "noise" else 0))
    return [
        (int(seed), float(off))
        for seed, off in list(zip(*design(), strict=True))[start : start + BATCH]
    ]


def perturb(g, offset):
    noisy = g.copy()
    noisy[g[:, 2].argmax(), 2] += offset * 10
    return noisy


def episode(env, seed, offset, model=None, tape=None):
    x, g = p.reset(env, N, seed, TASK)
    orig = x.copy()
    noisy = perturb(g, offset)
    changed = not np.array_equal(noisy, supports.scaled(noisy))
    if model is not None:
        model.reset()
    history = []
    for t in range(p.CAP[N]):
        if model is None:
            u = tape[t].copy()
        else:
            u = np.clip(model(x.copy(), noisy.copy()), -1, 1).astype(np.float32)
        x, success, stop = p.step(env, u)
        history.append(u)
        if stop:
            break
    p.check(stop and (success or len(history) == p.CAP[N]), "Bad stop")
    return dict(
        seed=seed,
        offset=offset,
        initial=orig,
        goal=g,
        reported=noisy,
        changed=changed,
        end=x,
        actions=np.stack(history),
        solved=success,
        length=len(history),
    )


def read(args):
    path, receipt, _ = paths(*args)
    meta = json.loads(receipt.read_text())
    p.check(
        meta["key"] == list(args)
        and meta["file"] == p.digest(path)
        and meta["study"] == p.digest(LOCK),
        "Bad receipt",
    )
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    p.check(
        all(np.isfinite(x).all() for x in d.values())
        and d["actions"].dtype == np.float32
        and abs(d["actions"]).max() <= 1,
        "Bad tape",
    )
    p.check(
        len(d["seed"]) == BATCH
        and d["actions"].shape == (d["length"].sum(), 5)
        and (d["length"] > 0).all()
        and (d["length"] <= p.CAP[N]).all()
        and (d["solved"] | (d["length"] == p.CAP[N])).all(),
        "Bad lengths",
    )
    p.check(meta["starts"] == trial.identities(d), "Unexpected resets")
    for i, (seed, offset) in enumerate(inputs(*args[:2])):
        p.check(d["seed"][i] == seed and d["offset"][i] == offset, "Bad index")
        y = perturb(d["goal"][i], offset)
        np.testing.assert_array_equal(y, d["reported"][i])
        p.check(
            bool(d["changed"][i]) != np.array_equal(y, supports.scaled(y)),
            "Bad intervention marker",
        )
    return d, meta


def paired(a, b):
    for k in ("initial", "goal", "reported", "changed", "seed", "offset"):
        np.testing.assert_array_equal(a[k], b[k])
    for changed, x, y in zip(
        a["changed"],
        trial.split_arrays(a, "actions", "length"),
        trial.split_arrays(b, "actions", "length"),
        strict=True,
    ):
        if not changed:
            np.testing.assert_array_equal(x, y)


def replay_key(d, file):
    return dict(
        end=p.key(d["end"]),
        actions=p.key(d["actions"]),
        receipt=p.digest(file),
        total=int(d["length"].sum()),
        solved=int(d["solved"].sum()),
    )


def worker(job):
    from .transport import Transport

    panel, block, replay = job
    if not hasattr(worker, "env"):
        worker.env = p.make(N)
    env = worker.env
    args = inputs(panel, block)
    both = []
    result = []
    for arm, cls in zip(ARMS, (supports.controller(), Transport), strict=True):
        key = panel, block, arm
        path, receipt, audit = paths(*key)
        if receipt.exists():
            d, _ = read(key)
        else:
            p.check(not replay, "Missing data")
            policy = cls(N, "fiber")
            d = trial.pack([episode(env, s, u, policy) for s, u in args])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **d)
            tmp.replace(path)
            meta = dict(
                key=list(key),
                study=p.digest(LOCK),
                file=p.digest(path),
                starts=trial.identities(d),
                weight=policy.weight_sha,
            )
            tmp.write_text(json.dumps(meta, indent=2) + "\n")
            tmp.replace(receipt)
            read(key)
        if replay and not audit.exists():
            tapes = trial.split_arrays(d, "actions", "length")
            again = trial.pack(
                [episode(env, s, u, tape=t) for (s, u), t in zip(args, tapes, strict=True)]
            )
            for k, v in again.items():
                np.testing.assert_array_equal(v, d[k])
            tmp = audit.with_suffix(".writing")
            tmp.write_text(json.dumps(replay_key(d, receipt), indent=2) + "\n")
            tmp.replace(audit)
        both.append(d)
        result.extend([int(d["solved"].sum()), int(d["changed"].sum()), int(d["length"].sum())])
    paired(*both)
    return panel, block, *result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "run", "replay"))
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    if a.phase == "lock":
        p.check(not ROOT.exists(), "Study exists")
        with LOCK.open("x") as f:
            f.write(json.dumps(spec(), indent=2) + "\n")
        print(verify())
    else:
        verify()
        jobs = [
            (panel, j, a.phase == "replay")
            for j in range(max(BLOCKS.values()))
            for panel, n in BLOCKS.items()
            if j < n
        ]
        with multiprocessing.get_context("forkserver").Pool(processes=a.workers) as pool:
            for i, summary in enumerate(pool.imap_unordered(worker, jobs), 1):
                print(f"{i}/{len(jobs)}", a.phase, *summary, flush=True)
