"""Transfer short feedback intervals to one frozen four-environment policy."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_coherence as visual
from . import omni_v12_continuation_eval as fork
from . import omni_v12_control as core
from . import omni_v12_deadline_check as bench
from . import omni_v12_foundation_eval as f
from . import omni_v12_history_eval as sense
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_path_repair as policy
from . import omni_v12_path_test as prior
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/path_cadence"
CLEAR = bench.CLEAR
START = 0
SIZE = 32
BLOCK = 8
PERIOD = {"initial": 25, "five": 5, "three": 3, "cold": 3, "self": 3}
KINDS = list(PERIOD)
KEYS = prior.KEYS


@torch.inference_mode()
def decide(net, z, g, history, period):
    assert period in (3, 5, 25)
    axes = history.shape[-1]
    mask = torch.zeros(1, 1, 5)
    mask[:, :, :axes] = 1
    prev = torch.zeros(1, 5, 5)
    prev[0, :, :axes] = torch.from_numpy(history)
    if period == 25:
        act, _ = policy.unroll(net, z, g, prev, mask)
    else:
        act = net.commands(z, g, prev) * mask
    tape = act[0, :period, :axes].numpy()
    assert np.isfinite(tape).all() and np.max(abs(tape)) <= 1
    return tape


@torch.inference_mode()
def trial(net, unused, db, env, i, setting, kind, history):
    j, x, g = db.select(i, setting)
    pair = f.sha(np.concatenate([x, g]))
    assert fork.execute(env, db, i, j, []) == 0
    events = []
    tape = []
    hit = 0
    initial = np.zeros_like(history) if kind == "cold" else history
    while len(tape) < 50:
        if tape:
            x = env.render()[None].copy()
        tic = time.monotonic()
        if not tape:
            target = prior.encode(net, x if kind == "self" else g)
        prev = np.asarray((initial.tolist() + tape)[-5:], dtype=np.float32)
        z = prior.encode(net, x)
        block = decide(net, z, target, prev, PERIOD[kind])
        ms = (time.monotonic() - tic) * 1000
        events.append(
            dict(
                at=len(tape),
                image=f.sha(x),
                latent=f.sha(z.numpy()),
                history=f.sha(prev),
                predictions=5 if kind == "initial" else 0,
                ms=ms,
                proposed=block.tolist(),
            )
        )
        for a in block[: 50 - len(tape)]:
            tape.append(a.tolist())
            _, _, done, trunc, _ = env.step(a.astype(np.float64))
            assert not trunc
            if done:
                hit = len(tape)
                break
        if hit:
            break
    replay = fork.execute(env, db, i, j, tape)
    assert hit == replay
    return dict(
        pair=pair,
        i=i,
        j=j,
        first=hit,
        replay=replay,
        actions=tape,
        events=events,
        target=f.sha(target.numpy()),
    )


def compare(net, base, db, env, i, setting, history):
    common = matched.CommonFrames(env)
    results = {}
    for k in KINDS:
        try:
            row = trial(net, base, db, common, i, setting, k, history)
        except AssertionError as e:
            tb = e.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if tb.tb_frame.f_code is not matched.CommonFrames.render.__code__:
                raise
            return dict(results={}, rejected=k, hits=common.hits, delta=common.max_delta)
        results[k] = row
    return dict(results=results, rejected=None, hits=common.hits, delta=common.max_delta)


def run():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", required=True, choices=(3072, 3073, 3074), type=int)
    fit = parser.parse_args().fit
    OUT = OUT / str(fit)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    f.seed(8435)
    v10, v11, manifests, protocols, runner = bench.libraries()
    net, _, weights = prior.models(fit)
    base = None
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    files = {t: CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json" for t in f.TASKS}
    spec = dict(
        matching="First verify original unwrapped simulator against eight archived pairs. Then require matching before/after frames with the same installed policy-independent CLEAR physics. Changes to collision mechanics are allowed only at installation.",
        code=file_digest(Path(__file__)),
        model=weights["parent"],
        fit=fit,
        keys=KEYS,
        start=START,
        history=sense.DIGEST,
        tasks=f.TASKS,
        settings=["standard", "cross"],
        size=SIZE,
        block=BLOCK,
        width=0,
        commit=PERIOD,
        budget=50,
        kinds=KINDS,
        registry=novel.REGISTRY,
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                control=core,
                coherence=visual,
                history_eval=sense,
                foundation_eval=f,
                continuation_eval=fork,
                v10=v10,
                path_repair=policy,
                path_test=prior,
                deadline_check=bench,
                runner=runner,
            ).items()
        },
        protocols={t: file_digest(v) for t, v in files.items()},
        criterion="Primary contrast every three actions versus the same shared model reobserving after 25. Five uses one predicted chunk of commands. Cold omits the five previous commands at reset. Self uses the initial image as the goal. Only the 25-action condition uses the transition at inference. Same four environments and history policy for all fits. Verify the common first three commands, action replay and both hit deadlines. Reject on any lost earlier success or input mismatch.",
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for lo in range(START, START + SIZE, BLOCK):
        for t in f.TASKS:
            guard = OUT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                db = novel.Unseen(t)
                history = sense.obtain(t)
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                m = manifests.load_manifest(files[t])
                protocol = protocols.protocol_from_dict(m["protocol"], strict=True)
                assert protocol.eval_budget == 50 and protocol.success_mode == "task-sustained"
                runner._install_task_success(
                    SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)])), t, protocol
                )
                before = bench.capture(env, archive)
                tic = time.monotonic()
                for i in range(lo, lo + BLOCK):
                    for setting in spec["settings"]:
                        out = OUT / setting / t / f"case_{i:03}.json"
                        out.parent.mkdir(exist_ok=True, parents=True)
                        if out.exists():
                            assert f.read(out)["plan"] == lock
                            continue
                        row = compare(net, base, db, env, i, setting, history[i])
                        save_json(out, dict(plan=lock, task=t, setting=setting, i=i, **row))
                        print(
                            t,
                            i,
                            setting,
                            [v["first"] for v in row["results"].values()],
                            row["rejected"],
                            round(time.monotonic() - tic, 1),
                            flush=True,
                        )
                after = bench.capture(env, archive)
                delta = abs(after.astype(np.int16) - before)
                assert delta.max() <= 1 and delta.mean() < 0.01
                post = dict(
                    reference=f.sha(before),
                    key=f.sha(after),
                    maximum=int(delta.max()),
                    mae=float(delta.mean()),
                )
                save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
