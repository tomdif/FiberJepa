"""Reuse fully charged ordinary action histories. Remap only after seven blocks.

This is a development replay of a previous panel with one known loss. The
same policy runs in all domains. Replay-prefix RGB hashes are checked so
a rendering change cannot masquerade as transfer.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from fiber import evaluate

from . import omni_v12_alignment_control as motor
from . import omni_v12_consistency_eval as earlier
from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = f.OUT.parent / "comparison/late"
CUT = 28


@torch.inference_mode()
def resume(test, db, net, ssl, estimate, i, setting, base):
    j, x, g = db.select(i, setting)
    assert base["pair"] == f.sha(np.concatenate([x, g])) and (i, j) == (base["i"], base["j"])
    assert not 0 < base["first"] <= CUT
    tape = base["actions"][:CUT]
    ms = base["ms"][: CUT // 4]
    pictures = base["pictures"][: CUT // 4]
    assert not fork.execute(test, db, i, j, tape[:-4])
    previous = test.render()[None].copy()
    for u in tape[-4:]:
        _, _, done, trunc, _ = test.step(np.asarray(u, dtype=np.float64))
        assert not done and not trunc
    now = test.render()[None].copy()
    check = [f.sha(previous), f.sha(now)]
    if check != base["pictures"][CUT // 4 - 1 : CUT // 4 + 1]:
        return dict(mismatch=check)
    agent = motor.Remap(net, ssl, estimate)
    agent.actor.steps = CUT
    agent.actor.previous = agent.actor.encode(previous)
    agent.actor.g = agent.actor.encode(g)
    # Previous commands must be expressed in the new internal coordinates.
    actual = np.clip(np.asarray(tape[-4:]) @ np.asarray(estimate), -1, 1)
    agent.actor.last = F.pad(
        torch.tensor(actual, device=agent.actor.g.device, dtype=torch.float32), (0, 8 - db.axes)
    )[None]
    while len(tape) < 50:
        if len(tape) > CUT:
            now = test.render()[None]
        pictures.append(f.sha(now))
        done, elapsed = fork.block(test, agent, db, i, now, g, tape)
        ms.append(elapsed)
        if done:
            break
    first = len(tape) if done else 0
    replay = fork.execute(test, db, i, j, tape)
    assert first == replay
    return dict(
        pair=base["pair"],
        i=i,
        j=j,
        actions=tape,
        desired=agent.issued[: len(tape) - CUT],
        first=first,
        replay=replay,
        ms=ms,
        pictures=pictures,
        check=check,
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
        criterion="Development reuse of the stricter calibration panel after inspecting one loss. Preserve all baseline actions for the first 28 commands. Only sessions selected by the original policy may adapt after that point. Check exact RGB at 24 and 28. Quarantine any mismatch and count it as unresolved. Retain the three training episodes in every session and reject any paired loss. No task or episode information for the controller.",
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
                    active = ctx["log"]["choice"] != 0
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
                        use = active and not 0 < base["first"] <= CUT
                        result = resume(test, db, net, ssl, ctx["matrix"], i, setting, base) if use else None
                        save_json(out, dict(plan=lock, parent=file_digest(src), adapt=result))
            post = matched.probe(env, archive, "rtx")
            save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
            print(t, "complete", round(time.monotonic() - tic, 1), flush=True)
        finally:
            evaluate.close_env(env)


if __name__ == "__main__":
    run()
