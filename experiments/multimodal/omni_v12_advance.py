"""Replay ordinary three-episode histories and estimate a control frame.

Keep the original 28-command prefix unless the validated change opposes
all nonzero commands. The latter case may adapt on the first step. This
is a replay of the consistency development panel with the same controls.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_consistency_eval as original
from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_late as delayed
from . import omni_v12_matched as matched
from . import omni_v12_meet as method
from . import omni_v12_predecessor_fit as fit
from . import omni_v12_reciprocal as policy
from . import omni_v12_recourse_eval as get
from .omni_v12_cache import file_digest, save_json

OUT = fit.OUT.parent / "comparison_advance"
motor = original.motor


@torch.inference_mode()
def observe(test, db, net, ssl, row):
    i = row["i"]
    j, x, g = db.select(i, "standard")
    assert row["j"] == j and row["pair"] == f.sha(np.concatenate([x, g]))
    assert not fork.execute(test, db, i, j, [])
    actor = motor.planner.Planner(net, ssl, "open")
    pics = []
    history = []
    states = []
    tape = row["actions"]
    first = 0
    for off, cmd in enumerate(tape):
        if off % 4 == 0:
            if off:
                x = test.render()[None]
            pics.append(f.sha(x))
            states.append(actor.encode(x))
            if off:
                a = torch.tensor(tape[off - 4 : off], device=states[-1].device, dtype=torch.float32)
                history.append((states[max(0, len(states) - 3)], states[-2], states[-1], a))
        _, _, hit, trunc, _ = test.step(np.asarray(cmd, dtype=np.float64))
        assert not trunc
        if hit:
            first = off + 1
            break
    assert first == row["first"] == row["replay"]
    return history, pics


def onset(mat):
    maximum = float(torch.linalg.eigvalsh(0.5 * (mat + mat.T))[-1])
    return 0 if maximum < -0.05 else delayed.CUT


def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.35)
    f.seed(8435)
    net, ssl = get.load()
    parent = original.OUT / "plan.json"
    prior = f.read(parent)
    source = fit.OUT / "plan.json"
    ck = fit.ROOT / "seed_42.pt"
    assert file_digest(ck) == f.read(fit.OUT / "seed_42.json")["sha"]
    assert get.WEIGHT == prior["model"] == f.read(source)["model"]
    back = method.install(net.world, ck, file_digest(source), 42)
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        model=get.WEIGHT,
        reverse=file_digest(ck),
        training=file_digest(source),
        parent=file_digest(parent),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                reciprocal=policy,
                predecessor=policy.reverse,
                alignment=policy.basis,
                meet=method,
                alignment_control=motor,
                recourse=motor.planner,
                recourse_eval=get,
                consistency_eval=original,
                late=delayed,
                matched=matched,
                foundation_eval=f,
                continuation_eval=fork,
            ).items()
        },
        steps=policy.NITER,
        cutoff=policy.CUTOFF,
        criterion="Development replay of the stricter session panel. Require exact history image hashes. Two histories fit one frame by gradient and polar projection in each orientation class. A third independently vetoes it. Only a validated change that opposes every direction can begin immediately. Others start after 28 identical controls. Score shared identity, signed and orthogonal sessions counting all three earlier episodes. Both 25 and 50 deadlines must be preserved in every trial. Flag any unmatched images or lost outcomes. No task-specific control input.",
    )
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for t in prior["tasks"]:
        guard = OUT / f"checks/{t}.json"
        guard.parent.mkdir(exist_ok=True, parents=True)
        if guard.exists():
            assert f.read(guard)["plan"] == lock
            continue
        env = evaluate.make_env(t)
        try:
            archive = f.Packed(t, "joint")
            db = f.Packed(t, "confirm")
            pre = matched.probe(env, archive, "rtx")
            tic = time.monotonic()
            for lo in prior["offsets"]:
                for kind in prior["conditions"]:
                    source_dir = original.OUT / kind / t
                    dest = OUT / kind / t
                    dest.mkdir(exist_ok=True, parents=True)
                    context = source_dir / f"session_{lo:03}.json"
                    raw = f.read(context)
                    assert raw["plan"] == spec["parent"]
                    test = motor.Actuator(env, raw["environment"])
                    out = dest / context.name
                    if not out.exists():
                        seq = []
                        pics = []
                        for x in raw["episodes"]:
                            hist, px = observe(test, archive, net, ssl, x)
                            seq.append(hist)
                            pics.append(px)
                        start = time.monotonic()
                        if pics == [x["pictures"] for x in raw["episodes"]]:
                            estimate, info = policy.infer(net.world, back, seq, db.axes)
                        else:
                            estimate, info = torch.eye(db.axes), dict(rejected=True)
                        save_json(
                            out,
                            dict(
                                plan=lock,
                                source=file_digest(context),
                                pictures=pics,
                                matrix=estimate.tolist(),
                                start=onset(estimate),
                                log=info,
                                seconds=time.monotonic() - start,
                            ),
                        )
                        del seq
                    ctx = f.read(out)
                    assert ctx["plan"] == lock
                    if ctx["log"].get("rejected"):
                        continue
                    for i in range(lo, lo + prior["group"]):
                        target = dest / f"case_{i:03}.json"
                        if target.exists():
                            assert f.read(target)["plan"] == lock
                            continue
                        src = source_dir / target.name
                        record = f.read(src)
                        assert record["context"] == file_digest(context) and record["plan"] == spec["parent"]
                        base = record["base"]
                        adapt = None
                        if ctx["log"]["pick"]:
                            if ctx["start"] == 0:
                                adapt = motor.control(test, db, net, ssl, ctx["matrix"], i, record["setting"])
                            elif not 0 < base["first"] <= delayed.CUT:
                                adapt = delayed.resume(
                                    test, db, net, ssl, ctx["matrix"], i, record["setting"], base
                                )
                        save_json(
                            target,
                            dict(plan=lock, source=file_digest(src), session=file_digest(out), adapt=adapt),
                        )
                print(t, lo, round(time.monotonic() - tic, 1), flush=True)
            post = matched.probe(env, archive, "rtx")
            save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
        finally:
            evaluate.close_env(env)


if __name__ == "__main__":
    run()
