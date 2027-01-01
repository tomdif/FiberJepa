"""Measure the causal first-block history intervention with full v10 search."""

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_continuation_eval as fork
from . import omni_v12_deadline_check as bench
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_recent_policy as policy
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/recent_full"
CLEAR = bench.CLEAR
WIDTH = 320
START = 32
SIZE = 8
BLOCK = 2
KINDS = ["empty", "past"]


def trial(net, base, db, env, i, setting, kind, past):
    j, x, g = db.select(i, setting)
    pair = f.sha(np.concatenate([x, g]))
    assert not fork.execute(env, db, i, j, [])
    sensor = bench.Stream(env, x[0])
    original = net.world.step_twin

    def count(z, vel, u, m):
        sensor.predictions += len(z)
        return original(z, vel, u, m)

    net.world.step_twin = count
    try:
        seed = 880131 + 197 * i
        f.seed(seed)
        history = policy.request(past, kind)
        prior = net.flow.encode_context
        log = []

        def submit(z, g, vel, mask, h, last):
            if not log:
                assert not last.count_nonzero()
                last = last.new_tensor(history)
            log.append(last.detach().clone())
            return prior(z, g, vel, mask, h, last)

        tic = time.monotonic()
        with patch.object(net.flow, "encode_context", submit):
            ok, at, tape = base.run_episode(sensor, g[0], db.axes, 50, seed)
        wall = time.monotonic() - tic
        assert tape == sensor.actions and len(tape) == (at if ok else 50)
    finally:
        del net.world.step_twin
    hit = sensor.hits[0] if sensor.hits else 0
    replay = fork.execute(env, db, i, j, sensor.actions)
    assert hit == replay == at
    return dict(
        pair=pair,
        i=i,
        j=j,
        seed=seed,
        first=hit,
        replay=replay,
        actions=tape,
        pictures=sensor.images,
        decisions=sensor.decisions,
        predictions=sensor.predictions,
        inputs=torch.cat(log, dim=0).float().cpu().tolist(),
        wall=wall,
    )


def compare(net, base, db, env, i, setting, past):
    common = matched.CommonFrames(env)
    results = {}
    for k in KINDS:
        try:
            row = trial(net, base, db, common, i, setting, k, past)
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
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.33)
    f.seed(8435)
    v10, v11, manifests, protocols, runner = bench.libraries()
    net, ssl = get.load()
    base = v10.ClearStrictShortHopPlanner(net, ssl, k_samples=WIDTH)
    folder = f.BASE / "results/multimodal/omni_v12/comparison/prior_window/"
    hashes = {t: file_digest(folder / (t + ".json")) for t in f.TASKS}
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    files = {t: CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json" for t in f.TASKS}
    spec = dict(
        matching="First verify original unwrapped simulator against eight archived pairs. Then require matching before/after frames with the same installed policy-independent CLEAR physics. Changes to collision mechanics are allowed only at installation.",
        code=file_digest(Path(__file__)),
        model=get.WEIGHT,
        start=START,
        history=hashes,
        tasks=f.TASKS,
        settings=["standard", "cross"],
        size=SIZE,
        block=BLOCK,
        width=WIDTH,
        rounds=3,
        kinds=KINDS,
        registry=novel.REGISTRY,
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                novel=novel,
                matched=matched,
                recourse_eval=get,
                foundation_eval=f,
                continuation_eval=fork,
                v10=v10,
                recent_policy=policy,
                deadline_check=bench,
                runner=runner,
            ).items()
        },
        protocols={t: file_digest(v) for t, v in files.items()},
        criterion="All 64 comparisons from the first half of the recent control block, starts 32 through 39. Install the upstream Strict success criteria. Use the frozen v10 planner with the same search budget and random seed. Only intervene on the first up to four strictly prior dataset commands seen by the actor. Record all calls and check them against executed actions. Report first success at 50 and 25 commands. Reject both arms for a failed common-frame test and withhold promotion for any lost success. No feedback from any partial groups.",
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
                r = f.read(folder / (t + ".json"))
                assert r["registry"] == novel.REGISTRY[t]
                past = {v["i"]: np.asarray(v["history"], np.float32) for v in r["records"]}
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
                        row = compare(net, base, db, env, i, setting, past[i])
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
