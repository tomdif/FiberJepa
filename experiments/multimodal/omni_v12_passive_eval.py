"""Control calibration from normal actions alone. Simulation only.

The ordinary trajectory and adaptation share all actions, state and
observations until the first proposed change. Reconstruct the unmodified
future using the logged prefix and the original policy state at the fork.
"""

import copy
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_alignment_control as motor
from . import omni_v12_alignment_eval as wiring
from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_passive as policy
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/passive"
START = 192
COUNT = 8
GROUP = 2
KINDS = ["ordinary", "signed", "dense"]


class First:
    def __init__(self, actor, original):
        self.actor = copy.copy(actor)
        self.actor.events = list(actor.events)
        self.first = np.asarray(original, dtype=np.float32)[None]

    def plan(self, x, g, d):
        if self.first is None:
            return self.actor.plan(x, g, d)
        a, self.first = self.first, None
        return a


def pair(env, db, net, ssl, i, setting, b):
    j, x, g = db.select(i, setting)
    key = f.sha(np.concatenate([x, g]))
    test = motor.Actuator(env, b)
    assert not fork.execute(test, db, i, j, [])
    agent = policy.Adaptive(net, ssl)
    tape = []
    ms = []
    images = []
    alt = None

    def finish(a, hit, frames, durations):
        found = len(a) if hit else 0
        replay = fork.execute(test, db, i, j, a)
        assert found == replay
        return dict(pair=key, i=i, j=j, actions=a, first=found, replay=replay, ms=durations, pictures=frames)

    while len(tape) < 50:
        if tape:
            x = test.render()[None]
        images.append(f.sha(x))
        n = len(tape)
        hit, dt = fork.block(test, agent, db, i, x, g, tape)
        if alt is None and agent.chosen:
            alt = First(agent.actor, agent.desired[-4:])
            other = tape[:n]
            frozen = x.copy()
            frames = images[:-1]
            durations = list(ms)
        ms.append(dt)
        if hit:
            break
    main = finish(tape, hit, images, ms)
    base = None
    if alt is not None:
        assert not fork.execute(test, db, i, j, other)
        while len(other) < 50:
            x = frozen if alt.first is not None else test.render()[None]
            frames.append(f.sha(x))
            done, dt = fork.block(test, alt, db, i, x, g, other)
            durations.append(dt)
            if done:
                break
        base = finish(other, done, frames, durations)
    return dict(
        main=main,
        base=base,
        desired=agent.desired[: len(tape)],
        picks=agent.picks,
        evidence=[a.tolist() for a in agent.history],
    )


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.21)
    f.seed(8435)
    net, ssl = get.load()
    path = OUT / "plan.json"
    OUT.mkdir(parents=True, exist_ok=True)
    offsets = list(range(START, START + COUNT, GROUP))
    seeds = [22081213 + 293 * i for i in offsets]
    spec = dict(
        model=get.WEIGHT,
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                alignment_control=motor,
                alignment_eval=wiring,
                passive=policy,
                recourse=policy.search,
                recourse_eval=get,
                foundation_eval=f,
                continuation_eval=fork,
                matched=matched,
            ).items()
        },
        tasks=f.TASKS,
        registry={t: file_digest(f.SOURCE / f"{t}.json") for t in f.TASKS},
        source="confirm",
        offsets=offsets,
        seeds=seeds,
        group=GROUP,
        conditions=KINDS,
        settings=["standard", "cross"],
        budget=50,
        commit=4,
        planner="open",
        criterion="Only RGB and issued commands. Each episode starts afresh. No prior calibration. Compare against the exact branch without adaptation in every case, both budgets. Extra model steps and any loss disallow claiming a cost-neutral improvement. Development panel.",
    )
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for lo, seed in zip(offsets, seeds, strict=True):
        for t in f.TASKS:
            guard = OUT / f"checks/{t}/block_{lo:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            env = evaluate.make_env(t)
            try:
                db = f.Packed(t, "confirm")
                archive = f.Packed(t, "joint")
                pre = matched.probe(env, archive, "rtx")
                tic = time.monotonic()
                for kind in KINDS:
                    b = wiring.transform(db.axes, kind, seed)
                    for i in range(lo, lo + GROUP):
                        for setting in spec["settings"]:
                            out = OUT / kind / setting / t / f"case_{i:03}.json"
                            out.parent.mkdir(exist_ok=True, parents=True)
                            if out.exists():
                                assert f.read(out)["plan"] == lock
                                continue
                            z = pair(env, db, net, ssl, i, setting, b)
                            save_json(
                                out,
                                dict(
                                    plan=lock,
                                    task=t,
                                    offset=lo,
                                    kind=kind,
                                    setting=setting,
                                    environment=b.tolist(),
                                    **z,
                                ),
                            )
                    print(t, lo, kind, round(time.monotonic() - tic, 1), flush=True)
                post = matched.probe(env, archive, "rtx")
                save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
