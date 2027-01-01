"""Pause a proposed actuator reversal while observed goal distance is falling.
The estimator uses previously charged histories. This local check only uses
images that the unchanged planner already observes. No simulator information
or reward is available to the controller.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from fiber import evaluate

from . import omni_v12_alignment_control as motor
from . import omni_v12_continuation_eval as fork
from . import omni_v12_control_repeat as earlier
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/responsive"
from . import omni_v12_late as delayed

CUT = delayed.CUT


def trigger(previous, now, step):
    assert 0 < step <= CUT and step % 4 == 0
    return step >= CUT or now >= previous


class Response(motor.Remap):
    def __init__(self, net, ssl, estimate):
        super().__init__(net, ssl, estimate)
        self.switch = None
        self.trace = []

    @torch.inference_mode()
    def plan(self, current, goal, axes):
        j = self.actor.steps
        if self.switch is None and j:
            # Compare the two actually observed frames in the same representation.
            target = self.actor.g.float()
            previous = (self.actor.previous.float() - target).square().mean().item()
            now = (self.actor.encode(current).float() - target).square().mean().item()
            self.trace.append([j, previous, now])
            if trigger(previous, now, j):
                self.switch = j
                new = self.actor.last[0, :, :axes].cpu().numpy() @ self.map
                self.actor.last = F.pad(
                    torch.as_tensor(np.clip(new, -1.0, 1.0), device=target.device, dtype=torch.float32),
                    (0, 8 - axes),
                )[None]
        if self.switch is not None:
            return super().plan(current, goal, axes)
        return self.actor.plan(current, goal, axes)


def control(env, db, net, ssl, map_est, i, setting):
    agent = Response(net, ssl, map_est)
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
        switch=agent.switch,
        trace=agent.trace,
        desired=agent.issued[: len(tape)],
        first=first,
        replay=replay,
        ms=ms,
        pictures=pictures,
    )


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.20)
    f.seed(8435)
    net, ssl = get.load()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "plan.json"
    parent = earlier.OUT / "plan.json"
    spec = f.read(parent)
    assert spec["model"] == get.WEIGHT and spec["code"] == file_digest(Path(earlier.__file__))
    assert all(
        spec["modules"][k] == file_digest(Path(mod.__file__))
        for k, mod in dict(
            alignment_control=motor,
            recourse=motor.planner,
            continuation_eval=fork,
            matched=matched,
            foundation_eval=f,
            recourse_eval=get,
        ).items()
    )
    plan = dict(
        parent=file_digest(parent),
        model=get.WEIGHT,
        code=file_digest(Path(__file__)),
        cut=CUT,
        implementation=file_digest(Path(delayed.__file__)),
        criterion="Development reuse of the reciprocal repeat panel after inspecting one loss. Only for a fully reversed actuator basis, observe at least one uncorrected block. If true visual error to goal keeps falling, defer reversal. Consent to reversal at the first non-decreasing block, or at 28 commands as in the existing delayed rule. Other mappings remain delayed until 28. Count all histories. Check exact parent prefixes on all changed paths. Count losses at 25 and 50 commands separately.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    for t in spec["tasks"]:
        guard = OUT / f"checks/{t}.json"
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
            for lo in spec["offsets"]:
                assert f.read(earlier.OUT / f"checks/{t}/block_{lo:03}.json")["plan"] == plan["parent"]
                for kind in spec["conditions"]:
                    directory = earlier.OUT / kind / t
                    context = directory / f"session_{lo:03}.json"
                    ctx = f.read(context)
                    assert ctx["plan"] == plan["parent"]
                    active = {s: v for s, v in ctx["estimates"].items() if v["log"]["pick"]}
                    test = motor.Actuator(env, ctx["environment"])
                    for i in range(lo, lo + spec["group"]):
                        setting = spec["settings"][(i - lo) % 2]
                        out = OUT / kind / t / f"case_{i:03}.json"
                        src = directory / out.name
                        row = f.read(src)
                        assert (
                            row["plan"] == plan["parent"]
                            and row["context"] == file_digest(context)
                            and row["setting"] == setting
                        )
                        if out.exists():
                            assert f.read(out)["plan"] == lock
                            continue
                        out.parent.mkdir(exist_ok=True, parents=True)
                        base = row["base"]
                        result = {}
                        reused = []
                        for s, v in active.items():
                            if v["start"] == CUT:
                                if not 0 < base["first"] <= CUT:
                                    result[s] = row["adapt"][s]
                                    reused.append(s)
                            else:
                                assert v["start"] == 0
                                if not 0 < base["first"] <= 4:
                                    value = control(test, db, net, ssl, v["matrix"], i, setting)
                                    pos = value["switch"]
                                    n = pos or len(value["actions"])
                                    if (
                                        value["actions"][:n] != base["actions"][:n]
                                        or value["pictures"][: 1 + n // 4] != base["pictures"][: 1 + n // 4]
                                    ):
                                        value["prefix_drift"] = True
                                    result[s] = value
                        save_json(out, dict(plan=lock, parent=file_digest(src), reused=reused, adapt=result))
            post = matched.probe(env, archive, "rtx")
            save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
            print(t, "complete", round(time.monotonic() - tic, 1), flush=True)
        finally:
            evaluate.close_env(env)


if __name__ == "__main__":
    run()
