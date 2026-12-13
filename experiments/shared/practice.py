"""Cold RGB control on procedurally generated PushT development cases."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from fiber.data import Archive
from fiber.evaluate import close_env, make_env, save_result, solve_batch

from .arrangements import CACHE, GROUPS, LENGTH, read_cases, reset, source
from .data import check, digest, signature
from .develop import summarize
from .extra import policy
from .feedback import Feedback
from .peer import CACHE as E5
from .peer import pinned, runtime
from .transcript import ROOT, read

DEST = ROOT / "arrangements"
BATCH = 16


class Scenes:
    """Only the evaluator reads scene IDs, seeds and hidden poses."""

    task = "pusht"

    def __init__(self, panel):
        rows = read_cases(panel)
        self.seeds = np.array([r["seed"] for r in rows])
        self.initial = np.array([r["initial"] for r in rows])
        self.goal = np.array([r["goal"] for r in rows])
        self.sha = digest(source(panel))
        self.panel = panel
        with np.load(CACHE / (panel + ".npz"), allow_pickle=False) as f:
            self.pixels = np.stack([f[k] for k in ("first", "last")], axis=1)
        check(
            self.pixels.shape == (len(rows), 2, 224, 224, 3) and self.pixels.dtype == np.uint8,
            "Images",
        )
        check(
            all(
                list(map(signature, x)) == row["frames"]
                for x, row in zip(self.pixels, rows, strict=True)
            ),
            "Scene cache",
        )
        self.rows = np.arange(len(rows)) * (LENGTH + 1)
        self.episodes = SimpleNamespace(
            ep=np.repeat(np.arange(len(rows)), LENGTH + 1),
            st=np.tile(np.arange(LENGTH + 1), len(rows)),
        )
        self.act = np.empty((0, 2), np.float32)

    def frames(self, rows):
        i, t = np.divmod(rows, LENGTH + 1)
        check(np.isin(t, [0, LENGTH]).all(), "Only initial and goal images")
        return self.pixels[i, t // LENGTH]

    def configure(self, env, row, d, seed):
        i, offset = divmod(row, LENGTH + 1)
        check(d == LENGTH and offset == 0, "Unexpected time")
        reset(env, self.seeds[i], self.initial[i], self.goal[i])
        check(np.array_equal(env.render(), self.pixels[i, 0]), "Start pixels changed")


def peer(seed, device):
    item = next(k for k in pinned()["training_seeds"] if k["seed"] == seed)
    runtime()
    with Archive("pusht") as db:
        return Feedback(item, "pusht", db, device, E5)


def collect(model, label, agent, db, envs, file, *, verbose=True):
    rows = db.rows
    config = dict(
        task="pusht",
        n=len(rows),
        budget=50,
        offset=LENGTH,
        history=False,
        panel=db.panel,
        input_sha256=db.sha,
        variant=label,
        batch=BATCH,
        policy=agent.meta,
        smoke=False,
    )
    if file.exists():
        obj = read(file)
        check(obj["config"] == config and [x["row"] for x in obj["records"]] == list(rows), "Stale")
        return
    check(agent.step == 5, "Require five commands between decisions")
    records = []
    for i in range(0, len(rows), BATCH):
        sub, _ = solve_batch(
            agent,
            db,
            rows[i : i + BATCH],
            i,
            history=False,
            save_actions=True,
            commit=agent.step,
            pool=envs,
        )
        records.extend(sub)
    s = summarize(records)
    save_result(file, dict(config=config, summary=s, records=records))
    if verbose:
        f = np.array([r["first_hit"] for r in records]).reshape(len(GROUPS), -1)
        print(
            model,
            label,
            s["solved"],
            s["by"]["25"],
            s["capped"],
            (f > 0).sum(1).tolist(),
            ((f > 0) & (f <= 25)).sum(1).tolist(),
            flush=True,
        )


def initialize():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(42)
    np.random.seed(42)


@torch.inference_mode()
def practice(model, settings, device):
    initialize()
    name = model.stem
    agents = {
        s: peer(int(s), device) if name == "e5" else policy(model, device, s) for s in settings
    }
    db = Scenes("practice")
    envs = []
    try:
        for _ in range(BATCH):
            envs.append(make_env("pusht"))
        for label, agent in agents.items():
            collect(name, label, agent, db, envs, DEST / db.panel / name / (label + ".json"))
    finally:
        for e in envs:
            close_env(e)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("settings", nargs="+")
    cli.add_argument("--device", default="cuda")
    practice(**vars(cli.parse_args()))
