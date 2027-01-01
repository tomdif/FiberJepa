"""Test transfer into the frozen v6 single-pass path on shared development cases."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate
from fiberjepa import omni_v6

from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_novel as novel
from . import omni_v12_tempo as method
from .omni_v12_cache import file_digest, save_json

ROOT = f.OUT.parent / "reactive/tempo"
SIZE = 32
BLOCK = 4


def rollout(env, db, model, kind, i, setting):
    j, x, g = db.select(i, setting)
    f.seed(125900 + i)
    db.configure(env, i, j)
    key = f.sha(np.concatenate([x, g]))
    initial = f.sha(env.render())
    policy = method.Reactive(model, kind)
    tape = []
    ms = []
    images = []
    while len(tape) < 50:
        if tape:
            x = env.render()[None]
        images.append(f.sha(x))
        done, elapsed = fork.block(env, policy, db, i, x, g, tape)
        ms.append(elapsed)
        if done:
            break
    first = len(tape) if done else 0
    act = fork.execute(env, db, i, j, tape)
    assert act == first
    return dict(
        pair=key,
        i=i,
        j=j,
        initial=initial,
        actions=tape,
        ms=ms,
        pictures=images,
        events=policy.events,
        first=first,
        replay=act,
    )


def trial(env, db, model, i, setting):
    env = matched.CommonFrames(env)
    results = {}
    for kind in method.MODES:
        if results and 0 < results["direct"]["first"] <= method.PREFIX:
            break
        row = rollout(env, db, model, kind, i, setting)
        if results:
            orig = results["direct"]
            assert row["initial"] == orig["initial"] and row["pair"] == orig["pair"]
            assert row["actions"][: method.PREFIX] == orig["actions"][: method.PREFIX]
            assert row["pictures"][:8] == orig["pictures"][:8]
            if not any(x["choice"] for x in row["events"]):
                assert row["actions"] == orig["actions"] and row["first"] == orig["first"]
        results[kind] = row
    return dict(results=results, maximum=env.max_delta, hits=env.hits)


def run():
    f.BASE = Path(".")
    f.SOURCE = f.BASE / "results/multimodal/omni_v12/foundation"
    f.MODEL = f.BASE / "models/multimodal/fiber_v6_omni.pt"
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.19)
    f.seed(8435)
    model = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    ROOT.mkdir(exist_ok=True, parents=True)
    spec = dict(
        model=f.WEIGHT,
        code=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(mod.__file__))
            for k, mod in dict(
                tempo=method, novel=novel, matched=matched, foundation_eval=f, continuation_eval=fork
            ).items()
        },
        release=file_digest(Path(method.release.__file__)),
        registry=novel.REGISTRY,
        tasks=f.TASKS,
        settings=["standard", "cross"],
        kinds=method.MODES,
        primary="split",
        device=torch.cuda.get_device_name(),
        size=SIZE,
        block=BLOCK,
        prefix=method.PREFIX,
        description="One v6 across domains. Frozen original single-pass direct head through command 28. Then one 84-path batch of two-block predictions for each variant. No extra physical probes. Preserve all 25-command outcomes by construction. Report each domain and both budgets. Screening cases only.",
    )
    path = ROOT / "plan.json"
    if path.exists():
        assert f.read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    for first in range(0, SIZE, BLOCK):
        for t in f.TASKS:
            guard = ROOT / "checks" / t / f"block_{first:03}.json"
            guard.parent.mkdir(exist_ok=True, parents=True)
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            tic = time.monotonic()
            env = evaluate.make_env(t)
            try:
                archive = f.Packed(t, "joint")
                before = matched.probe(env, archive, "a100")
                db = novel.Unseen(t)
                for i in range(first, first + BLOCK):
                    for setting in spec["settings"]:
                        out = ROOT / setting / t / f"case_{i:03}.json"
                        out.parent.mkdir(exist_ok=True, parents=True)
                        if out.exists():
                            assert f.read(out)["plan"] == lock
                            continue
                        info = trial(env, db, model, i, setting)
                        save_json(out, dict(plan=lock, task=t, setting=setting, **info))
                        print(
                            t,
                            setting,
                            i,
                            {k: x["first"] for k, x in info["results"].items()},
                            round(time.monotonic() - tic, 2),
                            flush=True,
                        )
                after = matched.probe(env, archive, "a100")
                save_json(
                    guard,
                    dict(
                        plan=lock,
                        before=before,
                        after=after,
                        seconds=time.monotonic() - tic,
                        peak=torch.cuda.max_memory_allocated(),
                    ),
                )
            finally:
                evaluate.close_env(env)


if __name__ == "__main__":
    run()
