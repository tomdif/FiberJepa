"""Matched suffix test for outcome-conditioned visual memory. No task routing."""

import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_memory_bias as method
from . import omni_v12_novel as novel
from . import omni_v12_recourse_eval as base
from .omni_v12_cache import file_digest, save_json

ROOT = f.OUT.parent / "comparison/memory_bias"
BLOCK = 4
START = 48
SIZE = 16
WEIGHT = base.WEIGHT


def trial(env, db, net, ssl, kind, i, setting):
    j, x, g = db.select(i, setting)
    key = f.sha(np.concatenate([x, g]))
    assert fork.execute(env, db, i, j, []) == 0
    runner = method.Planner(net, ssl, kind)
    ms = []
    tape = []
    pictures = []
    while len(tape) < 50:
        if tape:
            x = env.render()[None]
        pictures.append(f.sha(x))
        done, elapsed = fork.block(env, runner, db, i, x, g, tape)
        ms.append(elapsed)
        if done:
            break
    first = len(tape) if done else 0
    replay = fork.execute(env, db, i, j, tape)
    assert first == replay
    return dict(
        pair=key,
        i=i,
        j=j,
        ms=ms,
        events=runner.events,
        actions=tape,
        first=first,
        replay=replay,
        pictures=pictures,
    )


def group(env, db, net, ssl, i, setting):
    wrapped = matched.CommonFrames(env)
    rows = {}
    for k in method.MODES:
        if rows and 0 < rows["plain"]["first"] <= method.PREFIX:
            break
        try:
            row = trial(wrapped, db, net, ssl, k, i, setting)
        except AssertionError as exc:
            loc = traceback.extract_tb(exc.__traceback__)[-1]
            if (
                Path(loc.filename).resolve() != Path(matched.__file__).resolve()
                or loc.name != "render"
                or "max_delta" not in loc.line
            ):
                raise
            return dict(results={}, rejected="RGB mismatch", maximum=wrapped.max_delta)
        if rows:
            ref = rows["plain"]
            assert row["pair"] == ref["pair"]
            assert row["actions"][: method.PREFIX] == ref["actions"][: method.PREFIX]
            assert row["pictures"][:8] == ref["pictures"][:8]
            if all(e["pick"] == e["plain"] for e in row["events"]):
                assert row["actions"] == ref["actions"] and row["first"] == ref["first"]
        rows[k] = row
    return dict(results=rows, maximum=wrapped.max_delta)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.29)
    f.seed(8435)
    net, ssl = base.load()
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = ROOT / "plan.json"
    meta = dict(
        model=WEIGHT,
        settings=["standard", "cross"],
        tasks=f.TASKS,
        kinds=method.MODES,
        start=START,
        prefix=method.PREFIX,
        block=BLOCK,
        size=SIZE,
        width=method.baseline.WIDTH,
        horizon=method.baseline.LENGTH,
        budget=50,
        commit=4,
        source=file_digest(Path(__file__)),
        versions={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                memory_bias=method,
                recourse=method.baseline,
                recourse_eval=base,
                continuation_eval=fork,
                foundation_eval=f,
            ).items()
        },
        device=torch.cuda.get_device_name(),
        registry=novel.REGISTRY,
        criterion="New v10 development starts 48..63. Score errors vs plain primary, permuted errors and EKR-style local repulsion controls. All with 128 forecast steps. Preserve 25 outcomes and check per-case losses at 50. All equal history through command 28. Quarantine mismatched renders across common actions.",
    )
    if plan.exists():
        assert f.read(plan) == meta
    else:
        save_json(plan, meta)
    lock = file_digest(plan)
    for lo in range(START, START + SIZE, BLOCK):
        for t in f.TASKS:
            guard = ROOT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                db = novel.Unseen(t)
                tic = time.monotonic()
                for i in range(lo, lo + BLOCK):
                    for setting in meta["settings"]:
                        dst = ROOT / setting / t / f"case_{i:03}.json"
                        dst.parent.mkdir(exist_ok=True, parents=True)
                        if dst.exists():
                            assert f.read(dst)["plan"] == lock
                            continue
                        row = group(env, db, net, ssl, i, setting)
                        save_json(dst, dict(plan=lock, task=t, setting=setting, i=i, **row))
                        print(
                            t,
                            setting,
                            i,
                            [x["first"] for x in row["results"].values()],
                            round(time.monotonic() - tic, 1),
                            flush=True,
                        )
                post = matched.probe(env, archive, "rtx")
                save_json(
                    guard,
                    dict(
                        plan=lock,
                        before=pre,
                        after=post,
                        seconds=time.monotonic() - tic,
                        peak=torch.cuda.max_memory_allocated(),
                    ),
                )
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
