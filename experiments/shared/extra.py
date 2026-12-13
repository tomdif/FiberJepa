"""Stress the pooled policy on an additional set of PushT development cases."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env, save_result, solve_batch
from fiber.shared import tracker

from . import settings
from .data import check
from .develop import summarize
from .offprefix import PRACTICE, SELECTION, panels
from .public import build
from .transcript import ROOT, read

DEST = ROOT / "extension"
BATCH = 16
SEED = 588196


def policy(path, device, name):
    if path.name.startswith("tracker_"):
        if name in settings.TRIALS:
            return settings.build(path, device, name)
        return tracker.make(path, device, name)
    return build(path, device, name)


def attempt(agent, rule, db, rows, pool, history, file):
    params = dict(
        task=db.task,
        seed=SEED,
        init=SELECTION,
        history=history,
        variant=rule,
        n=PRACTICE,
        offset=25,
        budget=50,
        batch=BATCH,
        policy=agent.meta,
        smoke=False,
    )
    if file.exists():
        obj = read(file)
        check(obj["config"] == params and [x["row"] for x in obj["records"]] == list(rows), "Stale")
        return
    records = []
    for i in range(0, len(rows), BATCH):
        sub, _ = solve_batch(
            agent,
            db,
            rows[i : i + BATCH],
            SEED + i,
            history=history,
            save_actions=True,
            commit=agent.step,
            pool=pool,
        )
        records.extend(sub)
    check([x["row"] for x in records] == list(rows), "Wrong starts")
    s = summarize(records)
    save_result(file, dict(config=params, records=records, summary=s))
    print(rule, history, s["solved"], s["by"]["25"], round(s["capped"], 3), flush=True)


@torch.inference_mode()
def run(model, device, settings, history):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    agents = {k: policy(model, device, k) for k in settings}
    with Archive("pusht") as db:
        rows, _, n = panels(db)
        print("Eligible", n, "development", len(rows), flush=True)
        envs = []
        try:
            for _ in range(BATCH):
                envs.append(make_env(db.task))
            for name, agent in agents.items():
                for h in ["cold", "past"] if history == "both" else [history]:
                    path = DEST / model.stem / name / h / "pusht.json"
                    attempt(agent, name, db, rows, envs, h == "past", path)
        finally:
            for e in envs:
                close_env(e)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--settings", nargs="+", required=True)
    cli.add_argument("--history", choices=("cold", "past", "both"), default="both")
    run(**vars(cli.parse_args()))
