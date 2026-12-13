"""Select one online calibration rule using the five-command practice set only."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from fiber.response import TRIALS, wrap

from .actuation import PRACTICE, Scenes, altered, effective
from .actuation import apply as inputs
from .transcript import FITS, ROOT, check, emit, read
from .transfer import PUSH, SEED, pool, receipt, setup
from .transfer_methods import agent
from .turn_return import BATCH, BUDGET, GOAL, Arcs
from .turn_test import commands

OUT = ROOT / "response-practice"


def collect(actor, db, mode):
    from fiber.evaluate import solve_batch

    rows = []
    view = Scenes(db, mode)
    with altered(db.panel) as envs:
        for i in range(0, len(db.rows), BATCH):
            block, _ = solve_batch(
                actor,
                view,
                db.rows[i : i + BATCH],
                SEED[PUSH] + i,
                d=GOAL,
                budget=BUDGET,
                commit=actor.step,
                history=False,
                save_actions=True,
                pool=envs,
            )
            for item in block:
                item["effective_sha256"] = effective(item, mode)
                rows.append(item)
    return rows


def replay(db, rows, mode):
    check(len(rows) == len(db.rows), "Grid")
    with pool(db.panel, BATCH) as envs:
        for i, r in enumerate(rows):
            u = commands(r, i, "unified")
            check(effective(r, mode) == r["effective_sha256"], "Applied action digest")
            env = envs[i % BATCH]
            db.configure(env, int(db.rows[i]), GOAL, 0)
            for j, a in enumerate(inputs(u, mode, i), 1):
                _, _, ok, stop, _ = env.step(a)
                check(not stop and ok == (j == r["first_hit"]), f"Mismatch {i} at {j}")


def config(s, k, mode, db, policy):
    return dict(
        panel="practice",
        source=db.digest,
        mode=mode,
        fit=s,
        method=k,
        policy=policy,
        seed=SEED[PUSH],
        offset=GOAL,
        history=False,
        budget=BUDGET,
        batch=BATCH,
    )


@torch.inference_mode()
def run(seeds, methods, modes, device, dest, verify):
    from fiber.evaluate import save_result

    setup()
    db = Arcs("practice")
    for s in seeds:
        for k in methods:
            for mode in modes:
                who = wrap(agent("unified", s, device), k)
                path = dest / mode / str(s) / (k + ".json")
                proof = path.with_suffix(".verified.json")
                cfg = config(s, k, mode, db, who.meta)
                if not path.exists():
                    check(not verify and not proof.exists(), "Missing actions")
                    rows = collect(who, db, mode)
                    check(not path.exists(), "Collision")
                    save_result(path, dict(config=cfg, records=rows))
                doc = read(path)
                check(doc["config"] == cfg, "Inputs")
                replay(db, doc["records"], mode)
                emit(
                    proof,
                    receipt(path, "development", doc["records"]),
                    not verify and not proof.exists(),
                )
                print(k, s, mode, "replayed", len(db.rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, choices=FITS, nargs="+", default=FITS)
    p.add_argument("--methods", choices=TRIALS, nargs="+", default=tuple(TRIALS))
    p.add_argument("--modes", choices=PRACTICE, nargs="+", default=PRACTICE)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dest", type=Path, default=OUT)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
