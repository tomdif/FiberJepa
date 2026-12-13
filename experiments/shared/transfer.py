"""Evaluate the two long-route transfers and independently replay every command.

Smoke runs use practice images only. No interim grades are reported.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .transcript import FITS, ROOT, check, emit, read, sha
from .transfer_draw import EXTRA, GOAL, PUSH, ROOM, N, load
from .transfer_methods import METHODS, agent

OUT = ROOT / "transfer"
ARMS = {
    PUSH: ("unified", "shared", "short", "geometric", "short_geo", "lean", "lean_geo"),
    ROOM: ("unified", "shared", "straight", "unmapped"),
}
STEPS = {PUSH: 90, ROOM: 210}
SEED = {PUSH: 585681513, ROOM: 42}
BATCH = {PUSH: 16, ROOM: 10}


def setup():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)


class Endpoints:
    """Only the two archived frames are exposed to the policy."""

    act = np.zeros((0, 2), np.float32)

    def __init__(self, panel, dev=False):
        self.arr, self.digest = load(panel, dev)
        self.panel = panel
        self.task = "fourroom" if panel == ROOM else "pusht"
        self.rows = np.arange(len(self.arr["row"])) * (GOAL + 1)
        self.episodes = SimpleNamespace(
            ep=np.repeat(self.arr["episode"], GOAL + 1), st=np.repeat(self.arr["start"], GOAL + 1)
        )

    def frames(self, rows):
        i, t = np.divmod(rows, GOAL + 1)
        check(np.isin(t, [0, GOAL]).all(), "Unavailable frame")
        return self.arr["frames"][i, t // GOAL].copy()

    def configure(self, env, row, d, seed):
        j, t = divmod(row, GOAL + 1)
        check(t == 0 and d == GOAL, "Non-registered window")
        if self.panel == ROOM:
            from .horizon import reset

            item = {k: self.arr[k][j].copy() for k in ("state", *EXTRA)}
            item["pixels"] = self.arr["frames"][j]
            reset(env, self.task, item, seed)
        else:
            env.reset(seed=int(seed))
            env._set_state(self.arr["state"][j, 0].copy())
            env._set_goal_state(self.arr["state"][j, 1].copy())


@contextmanager
def pool(panel, n):
    from fiber.evaluate import close_env, make_env

    construct = make_env
    if panel == ROOM:
        from fiber.hbench import make

        construct = make
    task = "fourroom" if panel == ROOM else "pusht"
    group = []
    try:
        for _ in range(n):
            group.append(construct(task))
        yield group
    finally:
        for e in group:
            close_env(e)


def config(db, actor, method, key):
    panel = db.panel
    return dict(
        panel=panel,
        task=db.task,
        variant=method,
        policy=actor.meta,
        lock=key,
        source=db.digest,
        offset=GOAL,
        budget=STEPS[panel],
        seed=SEED[panel],
        history=False,
        commit=5,
        batch=BATCH[panel],
    )


def collect(db, actor, count):
    from fiber.evaluate import solve_batch

    panel = db.panel
    batch = BATCH[panel]
    records = []
    with pool(panel, min(count, batch)) as envs:
        for i in range(0, count, batch):
            part, _ = solve_batch(
                actor,
                db,
                db.rows[i : min(i + batch, count)],
                SEED[panel] + i,
                d=GOAL,
                budget=STEPS[panel],
                commit=5,
                history=False,
                save_actions=True,
                pool=envs,
            )
            records.extend(part)
    for j, item in enumerate(records):
        check(item["row"] == int(db.rows[j]), "Order")
        item["row"] = int(db.arr["row"][j])
    return records


def replay(db, records, count):
    from .exploration import trial

    panel = db.panel
    check(len(records) == count, "Incomplete")
    with pool(panel, min(count, BATCH[panel])) as envs:
        for i, r in enumerate(records):
            check(all(r[k] == int(db.arr[k][i]) for k in ("row", "episode", "start")), "Identity")
            hit = trial(r, 2, STEPS[panel])
            env = envs[i % len(envs)]
            db.configure(env, int(db.rows[i]), GOAL, SEED[panel] + i)
            for j, u in enumerate(np.asarray(r["actions"], dtype="<f4"), 1):
                _, _, term, trunc, _ = env.step(u.astype(np.float64))
                check(not trunc and term == (j == hit), f"Replay mismatch at {i} step {j}")


def receipt(path, key, records):
    return dict(
        file=sha(path.read_bytes()),
        lock=key,
        records=len(records),
        commands=sha(b"".join(bytes.fromhex(v["actions_sha256"]) for v in records)),
    )


def filename(panel, seed, method):
    return Path(panel) / str(seed) / (method + ".json")


@torch.inference_mode()
def run(mode, panel, seeds, methods, dest):
    from fiber.evaluate import save_result

    setup()
    smoke = mode == "smoke"
    db = Endpoints(panel, smoke)
    methods = methods or ARMS[panel]
    check(set(methods).issubset(ARMS[panel]), "Outside grid")
    if not smoke:
        from .transfer_lock import lock

        frozen, key = lock()
    for seed in seeds:
        for method in methods:
            if smoke:
                actor = agent(method, seed)
                count = min(BATCH[panel], len(db.rows))
                records = collect(db, actor, count)
                replay(db, records, count)
            else:
                cfg = frozen["policies"][str(seed)][method]
                cfg = {**frozen["panels"][panel], "policy": cfg, "lock": key, "variant": method}
                path = dest / filename(panel, seed, method)
                proof = path.with_suffix(".verified.json")
                count = N[panel]
                if not path.exists():
                    check(mode == "run" and not proof.exists(), "Missing output")
                    actor = agent(method, seed)
                    check(config(db, actor, method, key) == cfg, "Changed configuration")
                    records = collect(db, actor, count)
                    del actor
                    check(not path.exists(), "Output collision")
                    save_result(path, dict(config=cfg, records=records))
                obj = read(path)
                check(obj["config"] == cfg and db.digest == cfg["source"], "Changed run")
                records = obj["records"]
                replay(db, records, count)
                emit(proof, receipt(path, key, records), mode == "run" and not proof.exists())
                check(lock()[1] == key, "Registration changed")
            print(panel, seed, method, "replayed", count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "run", "verify"))
    p.add_argument("panel", choices=N)
    p.add_argument("--seeds", type=int, nargs="+", choices=FITS, default=FITS)
    p.add_argument("--methods", choices=METHODS, nargs="+")
    p.add_argument("--dest", type=Path, default=OUT)
    run(**vars(p.parse_args()))
