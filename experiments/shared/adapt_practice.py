"""Practice with gradual control drift and the original three response maps."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from fiber.adaptation import TRIALS, wrap

from . import actuation, loop_bench
from .challenge import digest
from .response import config
from .transcript import DOCS, FITS, ROOT, check, emit, read, sha
from .transfer import PUSH, SEED, pool, receipt, setup
from .transfer_lock import lock
from .turn_return import BATCH, BUDGET, GOAL, Arcs
from .turn_test import commands

HOME = DOCS / "adaptation"
OUT = ROOT / "adaptation"
MODES = (*actuation.PRACTICE, "drift")
STEPS = (5, 10)
TOTAL = 36864


def apply(u, mode, i, t):
    if mode != "drift":
        return actuation.transform(u, mode, i, t)
    check(0 <= t < BUDGET, "Command index")
    ramp = 1.0 - 2.0 * min(50, max(0, t - 9)) / 50
    a = ramp * (-0.25 if i % 2 else 0.25)
    b = ramp * (-0.125 if (i // 2) % 2 else 0.125)
    x, y = map(float, u)
    return np.array((min(1.0, max(-1.0, x + y * b)), min(1.0, max(-1.0, y + x * a))), dtype="<f8")


def effective(row, mode):
    a = np.asarray(row["actions"], np.float32)
    return np.stack([apply(u, mode, row["episode"], t) for t, u in enumerate(a)])


class Varied(actuation.Modified):
    def step(self, u):
        value = apply(u, self.mode, self.i, self.t)
        self.t += 1
        return self.env.step(value)


def policy_spec(data, method, s, t):
    spec = loop_bench.policy_spec(data, "hindsight", s, t)
    rule = TRIALS[method]
    spec["response"] = asdict(rule.settings())
    if method != "ordinary":
        spec["adaptation"] = asdict(rule)
    return spec


def describe(s, k, t, mode, db, meta):
    cfg = config(s, k, mode, db, meta)
    files = [
        Path("fiber/adaptation.py"),
        Path("fiber/response.py"),
        Path("experiments/shared/adapt_practice.py"),
        Path("experiments/shared/actuation.py"),
        HOME / "design.md",
        loop_bench.MANIFEST,
    ]
    return dict(cfg, interval=t, code={str(f): digest(f) for f in files})


def collect(actor, db, mode):
    from fiber.evaluate import solve_batch

    wrapped = actuation.Scenes(db, mode)
    rows = []
    with pool(db.panel, BATCH) as envs:
        sim = [Varied(v) for v in envs]
        for i in range(0, len(db.rows), BATCH):
            batch, _ = solve_batch(
                actor,
                wrapped,
                db.rows[i : i + BATCH],
                SEED[PUSH] + i,
                d=GOAL,
                budget=BUDGET,
                commit=actor.step,
                history=False,
                save_actions=True,
                pool=sim,
            )
            for r in batch:
                r["effective_sha256"] = sha(effective(r, mode).tobytes())
                rows.append(r)
    return rows


def replay(db, rows, mode):
    check(len(rows) == len(db.rows), "Incomplete panel")
    with pool(db.panel, BATCH) as envs:
        for i, r in enumerate(rows):
            commands(r, i, "unified")
            signals = effective(r, mode)
            check(sha(signals.tobytes()) == r["effective_sha256"], "Applied action")
            env = envs[i % BATCH]
            db.configure(env, int(db.rows[i]), GOAL, 0)
            for t, value in enumerate(signals, 1):
                _, _, ok, stop, _ = env.step(value)
                check(not stop and bool(ok) == (r["first_hit"] == t), "Incorrect first hit")


def name(mode, t, s, k):
    return Path(mode) / str(t) / str(s) / (k + ".json")


@torch.inference_mode()
def run(seeds, methods, modes, steps, dest, verify, smoke):
    from fiber.evaluate import save_result

    setup()
    prior, _ = lock()
    db = Arcs("practice")
    if smoke:
        db.rows = db.rows[:BATCH]
    for s in seeds:
        for t in steps:
            for k in methods:
                who = wrap(loop_bench.make_agent("hindsight", s, t), k)
                check(who.step == t and who.meta == policy_spec(prior, k, s, t), "Policy")
                for mode in modes:
                    if smoke:
                        replay(db, collect(who, db, mode), mode)
                        print("Smoke", s, t, k, mode, "complete", flush=True)
                        continue
                    file = dest / name(mode, t, s, k)
                    proof = file.with_suffix(".verified.json")
                    cfg = describe(s, k, t, mode, db, who.meta)
                    if not file.exists():
                        check(not verify and not proof.exists(), "Missing actions")
                        records = collect(who, db, mode)
                        save_result(file, dict(config=cfg, records=records))
                    payload = read(file)
                    check(payload["config"] == cfg, "Input provenance")
                    replay(db, payload["records"], mode)
                    emit(
                        proof,
                        receipt(file, "development", payload["records"]),
                        not verify and not proof.exists(),
                    )
                    print("Complete", s, t, k, mode, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    cli.add_argument("--steps", nargs="+", type=int, choices=STEPS, default=STEPS)
    cli.add_argument("--methods", nargs="+", choices=TRIALS, default=tuple(TRIALS))
    cli.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
