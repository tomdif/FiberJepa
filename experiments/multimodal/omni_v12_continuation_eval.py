"""Branch the identical online prefix once per trial at 28 commands.
For each branch replay the actions into a fresh reset, verify the image,
then execute a suffix with the saved planning memory. No simulator state
is used to decide when or where to branch.
"""

import argparse
import copy
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate
from fiberjepa import omni_v6

from . import omni_v12_continuation as method
from . import omni_v12_foundation_eval as original
from .omni_v12_cache import file_digest, save_json


def execute(env, db, i, j, tape):
    original.seed(125900 + i)
    db.configure(env, i, j)
    for step, u in enumerate(tape, 1):
        _, _, hit, trunc, _ = env.step(np.asarray(u, dtype=np.float64))
        assert not trunc
        if hit:
            return step
    return 0


def block(env, agent, db, i, x, g, tape):
    t = len(tape)
    assert t % 4 == 0
    torch.manual_seed(17119991 + 100 * i + t)
    tic = time.monotonic()
    y = agent.plan(x, g, db.axes)
    ms = (time.monotonic() - tic) * 1000.0
    assert y.shape == (1, 4, db.axes) and np.isfinite(y).all() and abs(y).max() <= 1.0
    for u in y[0, : min(4, 50 - t)]:
        tape.append(u.tolist())
        _, _, done, trunc, _ = env.step(u.astype(np.float64))
        assert not trunc
        if done:
            break
    return bool(done), ms


def paired(env, db, model, i, setting, cfg):
    j, x, g = db.select(i, setting)
    key = original.sha(np.concatenate([x, g]))
    execute(env, db, i, j, [])
    env.render()
    ref = method.Continuation(model, "reference", **cfg)
    prefix = []
    clock = []
    images = []
    while len(prefix) < method.PREFIX:
        if prefix:
            x = env.render()[None]
        images.append(original.sha(x))
        done, elapsed = block(env, ref, db, i, x, g, prefix)
        clock.append(elapsed)
        if done:
            break
    prior = dict(
        pair=key,
        i=i,
        j=j,
        setting=setting,
        actions=prefix,
        pictures=images,
        ms=clock,
        first=len(prefix) if done else 0,
    )
    if done:
        prior["replay"] = execute(env, db, i, j, prefix)
        return prior, {}
    assert len(prefix) == method.PREFIX and not ref.events
    seed_image = env.render()[None].copy()
    scores = {}
    for k in method.MODES:
        planner = method.Continuation(model, k, **cfg)
        planner._ep_cache = copy.deepcopy(ref._ep_cache)
        assert execute(env, db, i, j, prefix) == 0
        actual = env.render()[None]
        delta = abs(actual.astype(np.int16) - seed_image)
        actions = prefix.copy()
        ms = []
        pictures = []
        while len(actions) < 50:
            now = seed_image.copy() if len(actions) == method.PREFIX else env.render()[None]
            pictures.append(original.sha(now))
            done, elapsed = block(env, planner, db, i, now, g, actions)
            ms.append(elapsed)
            if done:
                break
        scores[k] = dict(
            actions=actions[method.PREFIX :],
            ms=ms,
            pictures=pictures,
            events=planner.events,
            replay=execute(env, db, i, j, actions),
            first=len(actions) if done else 0,
            delta_max=int(delta.max()),
            pixels_changed=int((delta != 0).any(-1).sum()),
        )
    return prior, scores


def run(a):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.28)
    original.seed(8435)
    model = omni_v6.load(original.MODEL, sha256=original.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    cfg = dict(k_samples=a.samples, flow_samples=min(80, a.samples // 3), cem_rounds=3)
    root = original.OUT.parent / "continuation" / a.name
    root.mkdir(exist_ok=True, parents=True)
    f = root / "plan.json"
    spec = dict(
        tasks=original.TASKS,
        model=original.WEIGHT,
        code=file_digest(Path(__file__)),
        actor=file_digest(Path(method.__file__)),
        pilot=file_digest(Path(original.__file__)),
        base=file_digest(Path(original.actor.__file__)),
        registry={t: file_digest(original.SOURCE / (t + ".json")) for t in original.TASKS},
        device=torch.cuda.get_device_name(),
        cfg=cfg,
        group=a.group,
        settings=["standard", "cross"],
        prefix=method.PREFIX,
        kinds=method.MODES,
        purpose="Prefix always uses the same frozen planner. Conditional suffix only after 28 unsuccessful commands. Every variant computes the same three forecasts per elite. Primary comparison persist versus reference. Late proposals and combined as controls.",
    )
    if f.exists():
        assert original.read(f) == spec
    else:
        save_json(f, spec)
    lock = file_digest(f)
    banks = {k: original.Packed(k, a.group) for k in original.TASKS}
    envs = {k: evaluate.make_env(k) for k in original.TASKS}
    try:
        for i in range(a.lo, a.hi):
            for setting in spec["settings"]:
                for task in original.TASKS:
                    out = root / setting / task
                    out.mkdir(parents=True, exist_ok=True)
                    path = out / f"case_{i:03}.json"
                    if path.exists():
                        assert original.read(path)["plan"] == lock
                        continue
                    early, scores = paired(envs[task], banks[task], model, i, setting, cfg)
                    save_json(path, dict(plan=lock, task=task, prefix=early, branches=scores))
                    print(
                        i,
                        setting,
                        task,
                        early["first"],
                        [
                            (
                                k,
                                v["first"],
                                v["replay"],
                                sum(int(u["changed"]) for u in v["events"]),
                                v["delta_max"],
                            )
                            for k, v in scores.items()
                        ],
                        flush=True,
                    )
    finally:
        for env in envs.values():
            evaluate.close_env(env)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=["joint", "confirm"], default="joint")
    p.add_argument("--name", required=True)
    p.add_argument("--samples", type=int, default=144)
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int, default=16)
    a = p.parse_args()
    assert a.name.isidentifier() and 0 <= a.lo < a.hi <= 256 and a.samples >= 144
    run(a)
