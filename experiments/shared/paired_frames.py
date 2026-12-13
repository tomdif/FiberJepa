"""Hold visual feedback fixed until the first differing decision in two policies."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .challenge import BATCH, FITS, SIZES, SOURCE, digest, draws, lock, make, raw_config
from .sampling import DIR, EVALUATION
from .transcript import ROOT, check, check_trial, emit, read, sha

TIME = 35
STEP = 5
PANELS = tuple(k for k, v in SOURCE.items() if v in ("reacher", "cube"))
METHODS = ("shared", "no_late")
OUT = ROOT / "paired"
TOTAL = 13056


def image_record(a, b):
    check(a.dtype == b.dtype == np.uint8 and a.shape == b.shape == (224, 224, 3), "Image pair")
    delta = np.abs(a.astype(np.int16) - b)
    return dict(
        first=sha(a.tobytes()),
        second=sha(b.tobytes()),
        pixels=int((delta > 0).any(-1).sum()),
        peak=int(delta.max()),
        total=int(delta.sum()),
    )


class Common:
    """The only input carried over from another trial is its observed RGB."""

    def __init__(self, policy, source=None):
        self.policy = policy
        self.source = source
        self.frames = {}
        self.diagnostics = []

    def recurrent(self, obs, memory):
        t = 0 if not obs.replan else memory[0][0]
        check(t % STEP == 0 and len(memory) == len(obs.current), "Decision")
        if t > TIME:
            return self.policy.recurrent(obs, memory)
        check(t not in self.frames, "Repeated step")
        if self.source is None:
            self.frames[t] = (
                obs.current.copy(),
                sha(obs.history.tobytes()),
                sha(obs.goal.tobytes()),
            )
        else:
            rgb, hist, goal = self.source.frames[t]
            check(
                sha(obs.history.tobytes()) == hist and sha(obs.goal.tobytes()) == goal,
                "Earlier input",
            )
            pairs = [image_record(a, b) for a, b in zip(rgb, obs.current, strict=True)]
            self.diagnostics.append(dict(time=t, frames=pairs, history=hist, goal=goal))
            self.frames[t] = True
            obs = replace(obs, current=rgb.copy())
        return self.policy.recurrent(obs, memory)


def compare(pair):
    a, b = pair
    check(all(a[k] == b[k] for k in ("episode", "row", "start")), "Case")
    x, y = (np.asarray(d["actions"], np.float32) for d in pair)
    check(np.array_equal(x[:TIME], y[:TIME]), "Early command discrepancy")
    check(
        (a["first_hit"] if a["first_hit"] <= TIME else 0)
        == (b["first_hit"] if b["first_hit"] <= TIME else 0),
        "Early success discrepancy",
    )
    n = min(len(x), len(y))
    diff = np.flatnonzero((x[:n] != y[:n]).any(axis=1))
    check(len(diff) or len(x) == len(y), "Simulated first hit")
    return int(diff[0] + 1) if len(diff) else 0


def config(panel, s, data, key):
    return dict(
        original=key,
        program=digest(__file__),
        design=digest(DIR / "paired.md"),
        decisions=list(range(0, TIME + 1, STEP)),
        reset=EVALUATION,
        methods={k: raw_config(data, key, panel, s, k) for k in METHODS},
    )


def collect(models, db, rows):
    from fiber.evaluate import solve_batch

    from .confirm import pool

    records = {k: [] for k in METHODS}
    comparisons = []
    with pool(db.task, BATCH) as a, pool(db.task, BATCH) as b:
        for i in range(0, len(rows), BATCH):
            primary = Common(models["shared"])
            matched = Common(models["no_late"], primary)
            for name, policy, envs in zip(METHODS, (primary, matched), (a, b), strict=True):
                batch, _ = solve_batch(
                    policy,
                    db,
                    rows[i : i + BATCH],
                    seed=EVALUATION + i,
                    commit=STEP,
                    history=False,
                    save_actions=True,
                    pool=envs,
                )
                records[name].extend(batch)
            check(set(primary.frames) == set(matched.frames), "Decision alignment")
            for trials in zip(*(records[k][i:] for k in METHODS), strict=True):
                compare(trials)
            comparisons.append(matched.diagnostics)
    return dict(records=records, comparisons=comparisons)


def proof(obj, path, cfg, expected):
    check(obj["config"] == cfg and set(obj["records"]) == set(METHODS), "Settings")
    rows = obj["records"]
    digests = {}
    task = SOURCE[expected[0]["panel"]]
    for k in METHODS:
        for trial, source in zip(rows[k], expected, strict=True):
            r, e, t, _ = check_trial(trial, task)
            check((r, e, t) == tuple(int(source[x]) for x in ("row", "episode", "start")), "Row")
        digests[k] = sha(b"".join(bytes.fromhex(t["actions_sha256"]) for t in rows[k]))
    for items in zip(*rows.values(), strict=True):
        compare(items)
    return dict(
        records=len(expected) * 2, actions=digests, original=cfg["original"], file=digest(path)
    )


def run(mode, panels, seeds, dest):
    from .confirm import replay, scene
    from .practice import initialize

    data, key = lock(weights=True)
    initialize()
    table = draws()
    for p in panels:
        with scene(p, table[p]) as db:
            for s in seeds:
                path = dest / p / f"{s}.json"
                receipt = path.with_suffix(".verified.json")
                cfg = config(p, s, data, key)
                if not path.exists():
                    check(mode == "run" and not receipt.exists(), "Output collision")
                    policies = {k: make(k, s, device="cuda") for k in METHODS}
                    for k in METHODS:
                        check(policies[k].meta == cfg["methods"][k]["policy"], "Policy")
                    payload = collect(policies, db, db.rows)
                    path.parent.mkdir(exist_ok=True, parents=True)
                    emit(path, dict(config=cfg, **payload), True)
                    del policies, payload
                obj = read(path)
                record = proof(obj, path, cfg, table[p])
                for k in METHODS:
                    replay(db, db.rows, obj["records"][k], EVALUATION, BATCH, True)
                emit(receipt, record, mode == "run" and not receipt.exists())
                print(p, s, len(db.rows) * 2, "replayed", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "verify"))
    cli.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    cli.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    cli.add_argument("--dest", type=Path, default=OUT)
    check(len(PANELS) == 4 and sum(SIZES[k] for k in PANELS) * 6 == TOTAL, "Scope")
    run(**vars(cli.parse_args()))
