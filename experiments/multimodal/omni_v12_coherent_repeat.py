"""Compare a fixed-budget trajectory covariance proposal with the original v10 and a
timing-shuffled control. No new fit. All domain differences stay inside the scorer.
"""

import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_coherent as policy
from . import omni_v12_continuation_eval as fork
from . import omni_v12_deadline_check as bench
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_recourse_eval as get
from . import omni_v12_tempo_sealed as panel
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/coherent_repeat"
CLEAR = bench.CLEAR
WIDTH = 320
START = 96
SIZE = 16
BLOCK = 2
KINDS = policy.VARIANTS


def trial(net, base, db, env, i, setting, kind):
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
        actor = policy.Search(base, kind)
        tic = time.monotonic()
        planner = base if kind == "base" else actor
        ok, at, tape = planner.run_episode(sensor, g[0], db.axes, 50, seed)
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
        updates=actor.updates,
        wall=wall,
    )


def compare(net, base, db, env, i, setting):
    common = matched.CommonFrames(env)
    results = {}
    for k in KINDS:
        try:
            row = trial(net, base, db, common, i, setting, k)
        except AssertionError as e:
            tb = e.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if tb.tb_frame.f_code is not matched.CommonFrames.render.__code__:
                raise
            return dict(results={}, rejected=k, hits=common.hits, delta=common.max_delta)
        if results:
            assert row["actions"][:25] == results["base"]["actions"][:25]
        results[k] = row
        if 0 < row["first"] <= 25:
            assert k == "base"
            break
    return dict(results=results, rejected=None, hits=common.hits, delta=common.max_delta)


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.33)
    f.seed(8435)
    v10, v11, manifests, protocols, runner = bench.libraries()
    net, ssl = get.load()
    base = v10.ClearStrictShortHopPlanner(net, ssl, k_samples=WIDTH)
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    files = {t: CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json" for t in f.TASKS}
    spec = dict(
        matching="First verify original unwrapped simulator against eight archived pairs. Then require matching before/after frames with the same installed policy-independent CLEAR physics. Changes to collision mechanics are allowed only at installation.",
        code=file_digest(Path(__file__)),
        model=get.WEIGHT,
        start=START,
        prefix=policy.PREFIX,
        replacements=policy.COUNT,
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
                tempo_sealed=panel,
                matched=matched,
                recourse_eval=get,
                foundation_eval=f,
                continuation_eval=fork,
                v10=v10,
                coherent=policy,
                deadline_check=bench,
                runner=runner,
            ).items()
        },
        protocols={t: file_digest(v) for t, v in files.items()},
        criterion="Different internal cases 96..111 from the v6 reserve, previously used for other studies. Test the frozen policy without tuning, Strict predicates installed. Match RGB with unchanged bounds for each common prefix. Reject the full pair on drift. Shared commands through the first 25. Match candidates and rounds. Log actual compute as decisions and horizon can change. Equal score or better for every domain and setting required, and any paired loss rejects promotion. Change only on the original detour flag after at least 25 commands. Compare with shuffling the samples separately at each time. Wait until all blocks are sealed before analysis.",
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
                db = panel.Reserved(t)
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
                        row = compare(net, base, db, env, i, setting)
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
