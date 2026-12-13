"""Give the public E5 actor a fresh image at each five-action decision.

This is a local comparison. Keep the published 25-command cadence separate.
The only changes are when to call get_action and how much time remains.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env, save_result, solve_batch

from .data import TASKS, check
from .develop import summarize
from .peer import CACHE, HISTORY, Peer, pinned, probe, runtime
from .plain import SEEDS
from .published import COHORTS
from .transcript import ROOT, read

DEST = ROOT / "feedback"
CLOCK = (5, 4, 3, 2, 1) * 2
BATCH = 10


class Feedback(Peer):
    step = 5

    def __init__(self, item, task, db, device, cache):
        super().__init__(item, task, db, device, cache)
        self.meta["horizons"] = list(CLOCK)

    @torch.inference_mode()
    def recurrent(self, obs, memory):
        i = {0 if k is None else k for k in memory}
        check(len(i) == 1 and len(memory) == len(obs.history), "Decision alignment")
        turn = i.pop()
        check(0 <= turn < len(CLOCK) and bool(turn) == obs.replan, "Clock")
        n = CLOCK[turn]
        actions = torch.as_tensor(obs.history, dtype=torch.float32, device=self.device)
        h = (actions - self.mu) / self.sd
        info = dict(
            pixels=self.pixels(obs.current),
            goal=self.pixels(obs.goal),
            action=h.reshape(len(h), 1, -1),
        )
        u = self.model.get_action(info, horizon=n)
        commands = (u.reshape(len(h), 5 * n, -1) * self.sd + self.mu).cpu().numpy()
        return commands, [turn + 1] * len(memory)


def simulate(agent, db, envs, e, panel, path, smoke):
    have = panel == HISTORY
    n = 100 if have else 50
    rows = db.episodes.sample(HISTORY if have else "lewm", n=n, seed=e)[: 2 if smoke else n]
    config = dict(
        task=db.task,
        policy=agent.meta,
        offset=25,
        budget=50,
        n=len(rows),
        history=have,
        panel=panel,
        batch=BATCH,
        seed=e,
        smoke=smoke,
    )
    if path.exists():
        obj = read(path)
        check(
            obj["config"] == config and [x["row"] for x in obj["records"]] == list(rows),
            "Stale output",
        )
        return
    records = []
    for i in range(0, len(rows), BATCH):
        block, _ = solve_batch(
            agent,
            db,
            rows[i : i + BATCH],
            e + i,
            commit=agent.step,
            history=have,
            save_actions=True,
            pool=envs,
        )
        records.extend(block)
    check([x["row"] for x in records] == list(rows), "Starts")
    summary = summarize(records)
    save_result(path, dict(config=config, records=records, summary=summary))
    print(db.task, agent.meta["seed"], panel, e, len(records), flush=True)


def main(seeds, tasks, device, cache, dest, smoke):
    check(not smoke or dest != DEST, "Smoke tests use scratch")
    records = pinned()["training_seeds"]
    runtime()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)
    for task in tasks:
        envs = []
        try:
            with Archive(task) as db:
                for item in records:
                    seed = item["seed"]
                    if seed not in seeds:
                        continue
                    agent = Feedback(item, task, db, device, cache)
                    agent.meta["probe"] = probe(agent, db)
                    if not envs:
                        for _ in range(2 if smoke else BATCH):
                            envs.append(make_env(task))
                    for panel, group in COHORTS.items():
                        for key in group:
                            file = dest / task / f"s{seed}_{panel}_{key}.json"
                            simulate(agent, db, envs, key, panel, file, smoke)
                    del agent
        finally:
            for e in envs:
                close_env(e)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    cli.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=DEST)
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--smoke", action="store_true")
    main(**vars(cli.parse_args()))
