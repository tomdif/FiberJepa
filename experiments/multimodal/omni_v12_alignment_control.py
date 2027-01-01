"""Test actuator identification by actual subsequent control on different episodes.

Fixed shared planner, one input adapter for all contexts. It only has the matrix inferred
by the RGB model on previous episodes. The evaluator introduces the hidden action map.
The ordinary baseline always runs and is checked on both budgets.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_alignment as inference
from . import omni_v12_alignment_eval as fit
from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_recourse as planner
from . import omni_v12_recourse_eval as study
from .omni_v12_cache import file_digest, save_json

OUT = fit.BASE.parent / "align_control"
START = 16
COUNT = 8
GROUP = 4


class Remap:
    def __init__(self, net, ssl, estimate):
        self.actor = planner.Planner(net, ssl, "open")
        self.map = np.asarray(estimate, dtype=np.float64)
        self.issued = []

    def plan(self, current, goal, axes):
        u = self.actor.plan(current, goal, axes)
        self.issued.extend(u[0].tolist())
        return np.clip(u @ self.map.T, -1, 1)


class Actuator:
    def __init__(self, env, wiring):
        self.env = env
        self.wiring = np.asarray(wiring, dtype=np.float64)

    def __getattr__(self, k):
        return getattr(self.env, k)

    def step(self, u):
        return self.env.step(np.clip(u @ self.wiring, -1, 1))


def control(env, db, net, ssl, map_est, i, setting):
    agent = Remap(net, ssl, map_est)
    j, x, g = db.select(i, setting)
    key = f.sha(np.concatenate([x, g]))
    fork.execute(env, db, i, j, [])
    tape = []
    ms = []
    pictures = []
    while len(tape) < 50:
        if tape:
            x = env.render()[None]
        pictures.append(f.sha(x))
        done, elapsed = fork.block(env, agent, db, i, x, g, tape)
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
        actions=tape,
        desired=agent.issued[: len(tape)],
        first=first,
        replay=replay,
        ms=ms,
        pictures=pictures,
    )


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.24)
    f.seed(8435)
    net, ssl = study.load()
    plan = OUT / "plan.json"
    OUT.mkdir(exist_ok=True, parents=True)
    prior = fit.BASE / "plan.json"
    sources = {
        k: file_digest(Path(v.__file__))
        for k, v in dict(
            alignment_eval=fit,
            alignment=inference,
            recourse_eval=study,
            recourse=planner,
            novel=novel,
            matched=matched,
            foundation_eval=f,
            continuation_eval=fork,
        ).items()
    }
    info = f.read(prior)
    assert (
        info["actor"] == sources["alignment"]
        and info["model"] == study.WEIGHT
        and info["source"] == sources["alignment_eval"]
    )
    spec = dict(
        model=study.WEIGHT,
        code=file_digest(Path(__file__)),
        modules=sources,
        tasks=f.TASKS,
        calibration=file_digest(prior),
        registry=novel.REGISTRY,
        start=START,
        count=COUNT,
        group=GROUP,
        conditions=fit.CASES,
        settings=["standard", "cross"],
        controls=["identity", "guard"],
        budget=50,
        commit=4,
        planner="open",
        sweeps=4,
        criterion="Calibration effort charged separately. Subsequent task performance is not first-episode performance. Check ordinary controls and wins/losses at 25 and 50 for all conditions. No branch or action correction if the inferred matrix equals identity. Development only.",
    )
    if plan.exists():
        assert f.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    for lo in range(START, START + COUNT, GROUP):
        offset = fit.OFFSETS[(lo - START) // GROUP]
        for t in f.TASKS:
            guard = OUT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            context = fit.BASE / t
            assert f.read(context / "guard.json")["plan"] == file_digest(prior)
            env = evaluate.make_env(t)
            try:
                db = novel.Unseen(t)
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                tic = time.monotonic()
                for kind in spec["conditions"]:
                    src = context / f"{kind}_{offset}.json"
                    ck = f.read(src)
                    assert ck["plan"] == spec["calibration"] and ck["axes"] == db.axes
                    known = {z["episode"] for z in ck["observations"]}
                    assert known.isdisjoint(
                        f.read(f.BASE / f"results/multimodal/omni_v12/fresh/{t}.json")["episode"]
                    )
                    mat = ck["fits"]["4"]["matrices"]
                    test = Actuator(env, ck["environment"])
                    for i in range(lo, lo + GROUP):
                        for setting in spec["settings"]:
                            out = OUT / kind / setting / t / f"case_{i:03}.json"
                            out.parent.mkdir(exist_ok=True, parents=True)
                            if out.exists():
                                assert f.read(out)["plan"] == lock
                                continue
                            rows = {}
                            for k in spec["controls"]:
                                if k == "guard" and mat[k] == mat["identity"]:
                                    continue
                                rows[k] = control(test, db, net, ssl, mat[k], i, setting)
                            save_json(
                                out,
                                dict(
                                    plan=lock,
                                    context=file_digest(src),
                                    task=t,
                                    offset=offset,
                                    kind=kind,
                                    setting=setting,
                                    results=rows,
                                ),
                            )
                    print(t, lo, kind, round(time.monotonic() - tic, 1), flush=True)
                post = matched.probe(env, archive, "rtx")
                save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
