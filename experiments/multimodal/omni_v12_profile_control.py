"""Shared visual corrections to a learned command prior."""

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate
from fiberjepa import omni_v5

from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_profile_direct as method
from .omni_v12_cache import file_digest, save_json

WEIGHT = "0bfdcf569d89c9db2d4867c0314bf6554804f00cf95dce9cd3c61b49465dcf96"
BASE = f.BASE / "models/multimodal/fiber_v10_clear_excluded_s0.pt"
ROOT = f.OUT.parent / "comparison/profile_control"
BLOCK = 4
SIZE = 16
START = 32


def load():
    assert file_digest(BASE) == WEIGHT
    raw = torch.load(BASE, weights_only=True, map_location="cpu")
    ck = raw["meta"]
    split = f.read(BASE.with_suffix(".train_split.json"))
    for t in f.TASKS:
        train = split[t]["train_episodes"]
        assert (
            hashlib.sha256(np.asarray(train, dtype="<i4").tobytes()).hexdigest()
            == ck["train_split_sha256"][t]
        )
        file = f.BASE / f"results/multimodal/omni_v12/fresh/{t}.json"
        assert file_digest(file) == novel.REGISTRY[t] and set(train).isdisjoint(f.read(file)["episode"])
    cfg = omni_v5.OmniV5Config(**raw["omni5_config"])
    mod = omni_v5.OmniV5Module(cfg).cuda()
    mod.load_state_dict(raw["omni5_state"], strict=True)
    mod.eval().requires_grad_(False)
    ssl = omni_v5.PureSSLLargeBackbones(cfg.dinov2_id, cfg.wavlm_id, cfg.roberta_id).cuda()
    ssl.load_vision()
    return mod, ssl


def trial(env, db, net, ssl, kind, i, setting, heads):
    j, x, g = db.select(i, setting)
    key = f.sha(np.concatenate([x, g]))
    assert fork.execute(env, db, i, j, []) == 0
    runner = method.Planner(net, ssl, kind, heads)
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


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.29)
    f.seed(8435)
    net, ssl = load()
    heads, hashes = method.load()
    ROOT.mkdir(exist_ok=True, parents=True)
    plan = ROOT / "plan.json"
    meta = dict(
        model=WEIGHT,
        weights=hashes,
        training=file_digest(method.FITS / "plan.json"),
        fit=method.SEED,
        settings=["standard", "cross"],
        tasks=f.TASKS,
        kinds=method.KINDS,
        block=BLOCK,
        size=SIZE,
        start=START,
        prefix=method.PREFIX,
        width=method.WIDTH,
        horizon=method.LENGTH,
        budget=50,
        commit=4,
        source=file_digest(Path(__file__)),
        versions={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                profile_direct=method,
                chord_direct=method.source,
                innovation_direct=method.reference,
                chord_net=method.policy,
                innovation_net=method.policy.prior,
                response_net=method.policy.visual,
                response_direct=method.reference.reference,
                coherence=method.covariance,
                control=method.policy.core,
                recourse=method.base,
                omni_v5=omni_v5,
                continuation_eval=fork,
                foundation_eval=f,
            ).items()
        },
        device=torch.cuda.get_device_name(),
        registry=novel.REGISTRY,
        criterion="128 development comparisons. Primary profile versus original direct controller and trained chord inverse by command 25 and 50. Use only Chord visual endpoint features to reconstruct the first four commands from a 24-command low-frequency profile. Check a mean-only control and restrained magnitude expansion. No task identifiers or actuation history for the three profile methods. Replan every four commands without forward search. Report all wins, losses, replays, exclusions and latency. Do not summarize before completing all cases.",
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
                        common = matched.CommonFrames(env)
                        rows = {}
                        rejected = None
                        for k in method.KINDS:
                            try:
                                row = trial(common, db, net, ssl, k, i, setting, heads)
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
