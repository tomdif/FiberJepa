"""Descriptive repeats of the released model on previously drawn tasks."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch

from fiber import combined, response

from . import interval, transfer, windows
from .challenge import digest
from .combined_lock import HOME, choices, metadata, prior_lock, weights
from .familiar import PANELS as FAMILIAR
from .horizon_report import TASKS as HORIZON
from .sampling import EVALUATION, SIZES, SOURCE, draws
from .ticks import FinalLook, calls
from .transcript import FITS, ROOT, TASKS, check, emit, read
from .transfer_draw import GOAL, PUSH, ROOM, N
from .turn_return import Arcs

OUT = ROOT / "combined-regression"
TOTAL = 53850
PANEL = (*FAMILIAR, "horizon", *SOURCE, "transfer", "deadlines", "turns")
SCHEDULE = ("five", "ten", "final")


@dataclass(frozen=True)
class Block:
    panel: str
    task: str
    seed: int
    n: int
    batch: int = 10
    offset: int = 25
    budget: int = 50
    clock: str = "five"

    @property
    def interface(self):
        return ROOM if self.task == "fourroom" else PUSH

    @property
    def step(self):
        return 5 if self.clock == "five" else 10

    @property
    def fork(self):
        return self.task == "fourroom" or self.panel == "horizon"

    def filename(self, fit):
        return Path(self.panel) / self.task / str(fit) / f"{self.clock}_{self.seed}.json"


def blocks():
    for p, group in FAMILIAR.items():
        for task in TASKS:
            for e in group:
                yield Block(p, task, e, 50 if p == "cold" else 100)
    for p, task in SOURCE.items():
        yield Block(p, task, EVALUATION, SIZES[p], batch=16)
    for k in SCHEDULE:
        for task, (d, budget) in HORIZON.items():
            yield Block("horizon", task, 42, 50, 10, d, budget, k)
        for p, sizes in (("transfer", N), ("deadlines", windows.SIZES), ("turns", {PUSH: 1024})):
            if k == "final" and p != "turns":
                continue
            for j, n in sizes.items():
                yield Block(
                    p,
                    "fourroom" if j == ROOM else "pusht",
                    transfer.SEED[j],
                    n,
                    transfer.BATCH[j],
                    GOAL,
                    transfer.STEPS[j],
                    k,
                )


@lru_cache
def signature():
    """Bind the earlier inputs, chosen policy and comparison protocol to the receipts."""
    from .transcript import sha

    files = [
        HOME / "regression.md",
        Path("experiments/shared/combined_repeat.py"),
        Path("experiments/shared/ticks.py"),
        Path("experiments/shared/combined_lock.py"),
        HOME.parent / "turn_return/lock.json",
        HOME.parent / "confirmation/lock.json",
        HOME.parent / "interval/lock.json",
        HOME.parent / "transfer/lock.json",
        HOME.parent / "hindsight/fits.json",
        HOME.parent / "secants/practice.json",
        *(
            Path("fiber") / (x + ".py")
            for x in (
                "combined",
                "response",
                "uncertainty",
                "swept",
                "secants",
                "interval",
                "spans",
            )
        ),
    ]
    return sha("".join(digest(f) for f in files).encode())


@lru_cache
def prior():
    return prior_lock()[0]


def config(b, s):
    spec = dict(metadata(prior(), "combined", s, b.step, choices()), device="cuda")
    if b.clock == "final":
        spec.update(commit=5, decisions_after=calls(b.budget))
    return dict(
        **asdict(b),
        fit=s,
        history=b.panel == "official",
        policy=spec,
        sources=signature(),
        fork="hjepa" if b.fork else "ordinary",
    )


def last_look(model, limit):
    """Keep the response memory and switch to the inner model for the last two calls."""
    inner = response.Calibrated(model.policy.actor, model.spec)
    bridge = SimpleNamespace(actor=inner, meta=model.meta, recurrent=model.recurrent)
    return FinalLook(bridge, limit)


def agent(b, s, cfg):
    path = weights("combined", s)
    check(digest(path) == cfg["policy"]["ckpt"], "Unexpected weights")
    model = combined.controller(path, "cuda", interval=b.step)
    if b.clock == "final":
        model = last_look(model, b.budget)
    check(model.step == cfg["policy"]["commit"] and model.meta == cfg["policy"], "Metadata")
    return model


@contextmanager
def scene(b):
    if b.panel in FAMILIAR:
        from fiber.data import Archive

        with Archive(b.task) as db:
            db.rows = db.episodes.public(b.n, b.seed, b.offset)
            yield db
    elif b.panel in SOURCE:
        from .confirm import scene as original

        with original(b.panel, draws()[b.panel]) as db:
            yield db
    elif b.panel == "horizon":
        from .horizon import Images

        yield Images(b.task)
    elif b.panel == "turns":
        yield Arcs("independent")
    elif b.panel == "transfer":
        yield transfer.Endpoints(b.interface)
    else:
        check(b.panel == "deadlines", "Unexpected panel")
        yield windows.Entries(b.interface)


def collect(b, db, who, cfg):
    from fiber.evaluate import solve_batch

    if b.panel == "horizon":
        from .interval_test import public

        return public(who, db, cfg)
    if b.panel in FAMILIAR or b.panel in SOURCE:
        from .confirm import pool

        rows = []
        with pool(db.task, b.batch) as group:
            for j in range(0, b.n, b.batch):
                data, _ = solve_batch(
                    who,
                    db,
                    db.rows[j : j + b.batch],
                    b.seed + j,
                    d=b.offset,
                    budget=b.budget,
                    commit=who.step,
                    history=cfg["history"],
                    save_actions=True,
                    pool=group,
                )
                rows.extend(data)
        return rows
    return interval.collect(who, db, b.budget)


def replay(b, db, rows):
    if b.panel == "horizon":
        from .horizon import replay as public

        public(db, rows)
    elif b.panel in FAMILIAR or b.panel in SOURCE:
        from .confirm import replay as previous

        previous(db, db.rows, rows, b.seed, b.batch, True)
    elif b.panel == "turns":
        from .turn_test import replay as turns

        turns(db, rows, "combined")
    else:
        transfer.replay(db, rows, b.n)


@torch.inference_mode()
def run(panels, tasks, seeds, clocks, dest, verify):
    from fiber.evaluate import save_result

    transfer.setup()
    runlist = [b for b in blocks() if b.panel in panels and b.task in tasks and b.clock in clocks]
    check(len({b.fork for b in runlist}) == 1, "Select one simulator fork per process")
    for b in runlist:
        with scene(b) as db:
            check(len(db.rows) == b.n, "Task count")
            for s in seeds:
                cfg = config(b, s)
                file = dest / b.filename(s)
                proof = file.with_suffix(".verified.json")
                if not file.exists():
                    check(not verify and not proof.exists(), "Missing file")
                    who = agent(b, s, cfg)
                    rows = collect(b, db, who, cfg)
                    del who
                    check(not file.exists(), "Trace collision")
                    save_result(file, dict(config=cfg, records=rows))
                saved = read(file)
                check(saved["config"] == cfg and len(saved["records"]) == b.n, "Provenance")
                replay(b, db, saved["records"])
                receipt = transfer.receipt(file, signature(), saved["records"])
                emit(proof, receipt, not verify and not proof.exists())
                print("replayed", b.filename(s), b.n, flush=True)


def grid():
    result = [(b, s) for b in blocks() for s in FITS]
    paths = {b.filename(s) for b, s in result}
    check(len(paths) == len(result) == 168 and sum(b.n for b, _ in result) == TOTAL, "Study size")
    for b, s in result:
        if b.clock == "final":
            check(replace(b, clock="ten").filename(s) in paths, "Missing timing control")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panels", nargs="+", choices=PANEL, required=True)
    cli.add_argument(
        "--tasks", nargs="+", choices=(*TASKS, "fourroom"), default=(*TASKS, "fourroom")
    )
    cli.add_argument("--seeds", nargs="+", type=int, choices=FITS, default=FITS)
    cli.add_argument("--clocks", nargs="+", choices=SCHEDULE, default=SCHEDULE)
    cli.add_argument("--dest", type=Path, default=OUT)
    cli.add_argument("--verify", action="store_true")
    grid()
    run(**vars(cli.parse_args()))
