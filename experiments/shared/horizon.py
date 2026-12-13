"""Run the unmodified shared checkpoint on the public H-JEPA image goals.

Use the authors' Stable WorldModel fork. Preserve its resets, budgets, stored
goal frames and native grades. The shared controller always acts in blocks of
five. Ant's body sensors and eight-dimensional actuators are out of scope
for this five-output policy.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from fiber import hbench as h
from fiber.evaluate import close_env, save_result, solve_batch
from fiber.shared import planner
from fiber.shared.policy import controller

from .transcript import FITS, ROOT, check, read, sha

TASKS = ("cube", "pusht", "fourroom")
OUT = ROOT / "horizon"
STEP = 5
BATCH = 10
SEED = 42
ARMS = ("shared", "paths")


class Extend:
    """Repeat the earlier planner's last complete clock cycle beyond command 50.

    Retain actual memory and actions. The deployed Shared policy needs no
    adapter because its clock is already periodic.
    """

    def __init__(self, agent):
        self.agent = agent
        self.meta = {**agent.meta, "long_clock": "repeat last cycle after 50"}
        self.step = agent.step
        check(
            agent.rule.horizons == (5, 4, 3, 2, 1) * 2 and agent.step == STEP, "Unexpected schedule"
        )

    def recurrent(self, obs, memory):
        carry = [(25, m[1]) if m is not None and m[0] == 50 else m for m in memory]
        return self.agent.recurrent(obs, carry)


def actor(name, seed, device, folder=Path("models/shared")):
    if name == "shared":
        return controller(folder / f"tracker_shared_full_{seed}_local.pt", device)
    check(name == "paths", "Unknown policy")
    return Extend(planner.make(folder / f"shared_full_{seed}.pt", device, "paths"))


class Images:
    """Serve first and last stored frames exactly as hbench.setup does."""

    def __init__(self, task):
        self.task = task
        self.cases = h.load_panel(task)
        self.offset = h.LABEL[task]
        self.width = 5 if task == "cube" else 2
        self.act = np.empty((0, self.width), np.float32)
        self.rows = (self.offset + 1) * np.arange(len(self.cases))
        self.episodes = SimpleNamespace(
            ep=np.repeat([c["episode"] for c in self.cases], self.offset + 1),
            st=np.repeat([c["start"] for c in self.cases], self.offset + 1),
        )
        check(
            len(self.cases) == 50
            and all(c["pixels"].shape == (2, 224, 224, 3) for c in self.cases),
            "Task file",
        )

    def frames(self, rows):
        i, t = np.divmod(rows, self.offset + 1)
        check(np.isin(t, [0, self.offset]).all(), "Only endpoints are available")
        return np.stack(
            [self.cases[j]["pixels"][k // self.offset] for j, k in zip(i, t, strict=True)]
        )

    def configure(self, env, row, d, seed):
        j, t = divmod(row, self.offset + 1)
        check(
            t == 0 and d == self.offset and env.action_space.shape == (self.width,),
            "Native problem",
        )
        reset(env, self.task, self.cases[j], seed)


def reset(env, task, case, seed):
    # _set_distractor_positions uses as_tensor and modifies the tensor during
    # env.step. Never lend the simulator the only copy of an archived start.
    if task == "fourroom":
        case = {**case, "distractor_xy": case["distractor_xy"].copy()}
    h.setup(env, task, case, seed)
    if task == "fourroom":
        check(np.array_equal(env.render(), case["pixels"][0]), "Reset differs from image")


@contextmanager
def pool(task):
    envs = []
    try:
        for _ in range(BATCH):
            envs.append(h.make(task))
        yield envs
    finally:
        for e in envs:
            close_env(e)


def validate(item, budget, width):
    hit = item["first_hit"]
    u = np.asarray(item["actions"], dtype="<f4")
    check(0 <= hit <= budget and item["success"] == bool(hit), "Native success")
    check(u.shape == (hit or budget, width) and np.abs(u).max() <= 1.000001, "Commands")
    check(
        sha(np.pad(u, ((0, budget - len(u)), (0, 0))).tobytes()) == item["actions_sha256"],
        "Padded commands",
    )
    return u


def replay(db, rows):
    task = db.task
    with pool(task) as envs:
        for i, (case, r) in enumerate(zip(db.cases, rows, strict=True)):
            check(
                r["row"] == db.rows[i] and all(r[k] == case[k] for k in ("episode", "start")),
                "Order",
            )
            u = validate(r, h.BUDGET[task], db.width)
            env = envs[i % BATCH]
            reset(env, task, case, SEED + i)
            for j, v in enumerate(u, 1):
                _, _, term, trunc, _ = env.step(v.astype(np.float64))
                check(term == (j == r["first_hit"]) and not trunc, "Action replay")


@torch.inference_mode()
def run(task, seeds, arms, device, dest, verify):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    db = Images(task)
    for s in seeds:
        for name in arms:
            policy = actor(name, s, device)
            cfg = dict(
                panel=h.FILES[task][1],
                task=task,
                offset=db.offset,
                seed=SEED,
                budget=h.BUDGET[task],
                batch=BATCH,
                commit=STEP,
                history=False,
                variant=name,
                policy=policy.meta,
            )
            path = dest / task / f"{name}_{s}.json"
            if not path.exists():
                check(not verify, "Missing trace")
                rows = []
                with pool(task) as envs:
                    for i in range(0, len(db.rows), BATCH):
                        records, _ = solve_batch(
                            policy,
                            db,
                            db.rows[i : i + BATCH],
                            SEED + i,
                            d=db.offset,
                            budget=h.BUDGET[task],
                            commit=STEP,
                            history=False,
                            save_actions=True,
                            pool=envs,
                        )
                        rows.extend(records)
                save_result(path, dict(config=cfg, records=rows))
            saved = read(path)
            check(saved["config"] == cfg, "Stale record")
            replay(db, saved["records"])
            f = np.array([r["first_hit"] for r in saved["records"]])
            print(
                task,
                s,
                name,
                "replayed",
                len(f),
                "solved",
                int((f > 0).sum()),
                "cost",
                np.where(f, f, h.BUDGET[task]).mean(),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=TASKS)
    cli.add_argument("--seeds", choices=FITS, type=int, nargs="+", default=FITS)
    cli.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--verify", action="store_true")
    run(**vars(cli.parse_args()))
