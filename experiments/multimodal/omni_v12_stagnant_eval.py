"""Check a single delayed recovery rule on all sources and under both training fits."""

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from fiber import evaluate
from fiberjepa import omni_v5

from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_speed_count as first
from . import omni_v12_speed_repeat as second
from . import omni_v12_stagnant as method
from .omni_v12_cache import file_digest, save_json

ROOT = f.OUT.parent / "comparison/stagnant_eval"
BLOCK = 4
SIZE = 16
STARTS = [16, 32]
KINDS = method.KINDS


def trial(env, db, net, ssl, kind, i, setting):
    j, x, g = db.select(i, setting)
    key = f.sha(np.concatenate([x, g]))
    assert fork.execute(env, db, i, j, []) == 0
    runner = method.Planner(net, ssl, kind)
    ms = []
    tape = []
    pictures = []
    stats = []
    score = method.base.score

    def measured(z, g, pred, unc, cmds):
        value = score(z, g, pred, unc, cmds)
        assert cmds.shape == (32, 4, 4, 8)
        stat = {"costs": value.tolist()}
        if len(stats) in (0, 7):
            stat["initial"] = cmds[:, :, :, : db.axes].reshape(32, 16, db.axes).tolist()
        stats.append(stat)
        return value

    while len(tape) < 50:
        if tape:
            x = env.render()[None]
        pictures.append(f.sha(x))
        with patch.object(method.base, "score", measured):
            done, elapsed = fork.block(env, runner, db, i, x, g, tape)
        assert len(stats) == len(runner.events)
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
        stats=stats,
        actions=tape,
        first=first,
        replay=replay,
        pictures=pictures,
    )


def run():
    global ROOT
    p = argparse.ArgumentParser()
    p.add_argument("--start", choices=STARTS, required=True, type=int)
    p.add_argument("--fit", choices=[0, 42], required=True, type=int)
    args = p.parse_args()
    fit = args.fit
    start = args.start
    source = second if fit == 42 else first
    ROOT = ROOT / str(start) / str(fit)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.29)
    f.seed(8435)
    net, ssl = source.load()
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = ROOT / "plan.json"
    meta = dict(
        model=source.WEIGHT,
        settings=["standard", "cross"],
        tasks=f.TASKS,
        kinds=KINDS,
        fit=fit,
        split=file_digest(source.BASE.with_suffix(".train_split.json")),
        block=BLOCK,
        size=SIZE,
        start=start,
        width=method.base.WIDTH,
        extra=method.EXTRA,
        horizon=method.base.LENGTH,
        budget=50,
        commit=4,
        source=file_digest(Path(__file__)),
        versions={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                speed_bank=method.speed,
                coverage_bank=method.bank,
                stagnant=method,
                speed_repeat=second,
                speed_count=first,
                inverse_span=method.speed.bridge,
                recourse=method.base,
                omni_v5=omni_v5,
                continuation_eval=fork,
                foundation_eval=f,
            ).items()
        },
        device=torch.cuda.get_device_name(),
        registry=novel.REGISTRY,
        prefix=method.PREFIX,
        window=method.WINDOW,
        criterion="Use the same shared controller on both settings in all four sources. Test development starts 16 and 32 separately in training fits 0 and 42. No change through 28 commands. Compare delayed Integral from 28 against the original 32 proposals. Primary rule Guarded keeps the original controller except when (1) latent distance to target has failed to set a new best for the last three observed command blocks and (2) at least two such blocks were less effective than predicted. At that single decision change to Integral for the remainder of the episode if both hold. Check every command, cost and observation before the split and the actual selected branch thereafter. Check all paired losses by 25 and 50, reject on input mismatch. Equal 128 forecasts per decision. No connection to the published comparison.",
    )
    if plan.exists():
        assert f.read(plan) == meta
    else:
        save_json(plan, meta)
    lock = file_digest(plan)
    for lo in range(start, start + SIZE, BLOCK):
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
                        common = matched.CommonFrames(env)
                        rows = {}
                        rejected = None
                        for k in KINDS:
                            try:
                                row = trial(common, db, net, ssl, k, i, setting)
                            except AssertionError as e:
                                tb = e.__traceback__
                                while tb.tb_next:
                                    tb = tb.tb_next
                                if tb.tb_frame.f_code is not matched.CommonFrames.render.__code__:
                                    raise
                                rows = {}
                                rejected = k
                                break
                            rows[k] = row

                        save_json(
                            dst,
                            dict(
                                plan=lock,
                                task=t,
                                setting=setting,
                                i=i,
                                results=rows,
                                rejected=rejected,
                                max_delta=common.max_delta,
                                hits=common.hits,
                            ),
                        )
                        print(
                            t,
                            setting,
                            i,
                            len(rows),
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
