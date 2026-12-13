"""Where is the bottleneck, proposing a path or choosing one?

Diagnostic only. Save the entire first search before any trajectory is
replayed. The controller never sees the execution of an alternative.
Only the previously published generated practice images are used.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fiber.shared.tracker import rescue
from fiber.unified import controller

from .arrangements import reset
from .challenge import digest
from .transcript import FITS, ROOT, check, emit, read, sha
from .transfer import pool, setup
from .transfer_methods import weights
from .turn_return import BATCH, GOAL, Arcs
from .uncertainty import OUT as PRACTICE

OUT = ROOT / "candidates"
WIDTH = 641
MOVES = 25
N = 256


def reference(s):
    return PRACTICE / "composed" / "5" / str(s) / "plain.json"


def capture(actor, obs):
    """Trace the actual score calls without changing any input, plan or score."""
    chunks = []
    evaluate = actor.score

    def tap(x, g, h, m, view, base, bank):
        values = evaluate(x, g, h, m, view, base, bank)
        chunks.append((values, bank, view, base, h))
        return values

    n = len(obs.current)
    check("score" not in vars(actor), "Use base Unified")
    actor.score = tap
    try:
        plan, _ = actor.recurrent(obs, [None] * n)
    finally:
        del actor.score
    check([c[1].size(1) for c in chunks] == [129, 128, 128, 128, 128], "Search")
    check(plan.shape == (n, MOVES, 2), "Output")
    costs = torch.cat([c[0] for c in chunks], 1)
    bank = torch.cat([c[1] for c in chunks], 1)
    _, _, view, base, h = chunks[0]
    # Every hypothetical winner is subject to the same blend and rescue as the real winner.
    sent = torch.lerp(base[:, None], bank, view.active[:, None, None, None])
    sent = rescue(view, sent.flatten(1, 2), 0).reshape_as(sent)[..., :2].contiguous()
    future = torch.cat([actor.lens.forecast(view, h, c[1]) for c in chunks], 1)
    best = costs.argmin(1)
    result = sent[torch.arange(n), best].cpu().numpy()
    check(np.array_equal(result, plan), "Winner mismatch")
    record = dict(
        commands=sent,
        score=costs,
        selected=best,
        forecast=future,
        goal=view.goal,
        state=view.state,
        weight=view.active,
    )
    return {k: v.cpu().numpy().copy() for k, v in record.items()}


def filename(s, i):
    return Path(str(s)) / f"{i:02d}"


def save(p, values):
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists():
        with np.load(p, allow_pickle=False) as f:
            check(
                set(values) == set(f.files)
                and all(np.array_equal(v, f[k]) for k, v in values.items()),
                "Changed " + str(p),
            )
        return
    with p.open("xb") as f:
        np.savez_compressed(f, **values)


@torch.inference_mode()
def propose(db, s, i, dest, verify=False):
    from fiber.evaluate import Observations

    actor = controller(weights("unified", s))
    prior = read(reference(s))["records"]
    rows = db.rows[i * BATCH : (i + 1) * BATCH]
    obs = Observations(
        db.frames(rows), db.frames(rows + GOAL), np.zeros((BATCH, 5, 2), np.float32), False
    )
    items = capture(actor, obs)
    path = dest / filename(s, i) / "plans.npz"
    check(not verify or path.exists(), "Missing proposals")
    validate(items, prior, i)
    save(path, items)
    return path


def validate(items, prior, i):
    check(all(np.isfinite(v).all() for v in items.values()), "Nonfinite")
    moves = items["commands"]
    ids = items["selected"]
    check(
        moves.shape == (BATCH, WIDTH, MOVES, 2)
        and moves.dtype == np.float32
        and np.max(np.abs(moves)) <= 1.000001,
        "Commands",
    )
    check(
        items["score"].shape == (BATCH, WIDTH) and np.array_equal(ids, items["score"].argmin(1)),
        "Score",
    )
    check(
        items["forecast"].shape == (BATCH, WIDTH, 6)
        and items["goal"].shape == (BATCH, 6)
        and items["state"].shape == (BATCH, 6)
        and items["weight"].shape == (BATCH,),
        "View",
    )
    for j, q in enumerate(ids):
        r = prior[i * BATCH + j]
        u = np.asarray(r["actions"][:5], np.float32)
        check(np.array_equal(u, moves[j, q, : len(u)]), "Known prefix")


def assess(env, case, commands):
    goal = np.asarray(case["goal"], dtype=float)
    reset(env, case["seed"], np.asarray(case["initial"], dtype=float), goal)
    first = 0
    for t, u in enumerate(commands, 1):
        obs, _, done, truncated, _ = env.step(u.astype(np.float64))
        check(not truncated, "Truncation")
        if done and not first:
            first = t
    state = obs["state"]
    delta = state - goal
    angle = abs(delta[4])
    error = [
        np.linalg.norm(delta[:2]),
        np.linalg.norm(delta[2:4]),
        np.rad2deg(min(angle, 2 * np.pi - angle)),
    ]
    check(bool(done) == bool(np.hypot(*error[:2]) < 20 and error[2] < 20), "Terminal condition")
    return first, error


def evaluate(db, s, i, dest, verify=False):
    path = dest / filename(s, i)
    trace = path / "plans.npz"
    replay = path / "actual.npz"
    check(not verify or replay.exists(), "Missing outcomes")
    with np.load(trace, allow_pickle=False) as f:
        items = dict(f)
    validate(items, read(reference(s))["records"], i)
    t = time.perf_counter()
    first = np.zeros((BATCH, WIDTH), np.uint8)
    last = np.zeros((BATCH, WIDTH, 3), np.float32)
    with pool(db.panel, 1) as envs:
        for j, a in enumerate(items["commands"]):
            case = db.source[i * BATCH + j]
            for k, path_u in enumerate(a):
                first[j, k], last[j, k] = assess(envs[0], case, path_u)
            print(s, i, j, WIDTH, round(time.perf_counter() - t, 2), flush=True)
    save(replay, dict(first=first, last=last))
    proof = path / "receipt.json"
    emit(
        proof,
        record(db.digest, s, i, digest(reference(s)), trace, replay),
        not verify and not proof.exists(),
    )


def record(source, s, i, ref, trace, replay):
    return dict(
        source=source,
        fit=s,
        batch=i,
        interval=MOVES,
        width=WIDTH,
        prefix=ref,
        plans=sha(trace.read_bytes()),
        actual=sha(replay.read_bytes()),
    )


def run(mode, seed, batches, dest):
    setup()
    db = Arcs("practice")
    for i in batches:
        if mode in ("propose", "verify"):
            p = propose(db, seed, i, dest, mode == "verify")
            print(seed, i, digest(p), flush=True)
        if mode in ("replay", "verify"):
            evaluate(db, seed, i, dest, mode == "verify")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("propose", "replay", "verify"))
    cli.add_argument("--seed", type=int, choices=FITS, required=True)
    cli.add_argument(
        "--batches", type=int, choices=range(N // BATCH), nargs="+", default=range(N // BATCH)
    )
    cli.add_argument("--dest", type=Path, default=OUT)
    run(**vars(cli.parse_args()))
