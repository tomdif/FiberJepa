"""Isolate rendering for the same four-domain model, verify archived controls
before and after switching simulators. No simulator state is passed to the
policy. An ID is used only to select an evaluation environment.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate
from fiberjepa import omni_v6

from . import omni_v12_continuation as method
from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from .omni_v12_cache import file_digest, save_json


class CommonFrames:
    """When two variants have so far issued exactly the same commands,
    supply identical RGB frames. Never reuse across cases or after divergence.
    """

    def __init__(self, env):
        self.env = env
        self.cache = {}
        self.max_delta = 0
        self.hits = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kw):
        self.tape = b""
        return self.env.reset(*args, **kw)

    def step(self, a):
        self.tape += np.asarray(a, dtype="<f8").tobytes()
        return self.env.step(a)

    def render(self):
        x = self.env.render().copy()
        prior = self.cache.get(self.tape)
        if prior is None:
            self.cache[self.tape] = x
        else:
            self.hits += 1
            diff = abs(prior.astype(np.int16) - x)
            self.max_delta = max(self.max_delta, int(diff.max()))
            assert self.max_delta <= 1 and diff.mean() < 0.01
            x = prior.copy()
        return x


def probe(env, db, pod):
    t = db.task
    root = f.OUT.parent / "rgb_drift"
    src = f.BASE / f"results/multimodal/omni_v5/joint/fiber_v5_omni/{t}_omni_cem.json"
    ref = f.read(root / f"{pod}.json")["inputs"][t]
    frame = root / f"{pod}_{t}.npz"
    assert file_digest(src) == ref["input"] and file_digest(frame) == ref["out"]
    records = f.read(src)["records"]
    with np.load(frame) as pack:
        rgb = pack["frames"][0]
    imgs = []
    for i in range(8):
        f.seed(125900 + i)
        db.configure(env, i, i)
        u = env.render().copy()
        for a in records[i]["actions"][:4]:
            env.step(np.asarray(a, np.float64))
        imgs.append(np.stack([u, env.render().copy()]))
    x = np.stack(imgs)
    delta = np.abs(x.astype(np.int16) - rgb)
    assert delta.max() <= 1 and delta.mean() < 0.01, (t, delta.max(), delta.mean())
    return dict(key=f.sha(x), reference=f.sha(rgb), maximum=int(delta.max()), mae=float(delta.mean()))


def run(a):
    assert a.pod == "a100" and a.compare in ("all", "persist")
    if a.pod == "a100":
        f.BASE = Path(".")
        f.SOURCE = f.BASE / "results/multimodal/omni_v12/foundation"
        f.MODEL = f.BASE / "models/multimodal/fiber_v6_omni.pt"
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(a.limit)
    f.seed(8435)
    model = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    cfg = dict(k_samples=a.samples, flow_samples=min(80, a.samples // 3), cem_rounds=3)
    if a.compare == "persist":
        method.MODES[:] = ["reference", "persist"]
    elif a.compare == "pulses":
        method.MODES[:] = ["reference", "cycles", "rescue", "control"]
    root = f.OUT.parent / "isolated" / a.name
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "plan.json"
    spec = dict(
        pod=a.pod,
        tasks=f.TASKS,
        model=f.WEIGHT,
        device=torch.cuda.get_device_name(),
        cfg=cfg,
        code=file_digest(Path(__file__)),
        actor=file_digest(Path(method.__file__)),
        paired=file_digest(Path(fork.__file__)),
        pilot=file_digest(Path(f.__file__)),
        base=file_digest(Path(f.actor.__file__)),
        registry={t: file_digest(f.SOURCE / (t + ".json")) for t in f.TASKS},
        group=a.group,
        settings=["standard", "cross"],
        prefix=0 if a.compare == "pulses" else method.PREFIX,
        kinds=method.MODES,
        lo=a.lo,
        hi=a.hi,
        block=a.block,
        compare=a.compare,
        tests=file_digest(f.OUT.parent / f"rgb_drift/{a.pod}.json"),
    )
    if dest.exists():
        assert f.read(dest) == spec
    else:
        save_json(dest, spec)
    lock = file_digest(dest)
    for first in range(a.lo, a.hi, a.block):
        for task in ["reacher", "pusht", "tworoom", "cube"]:
            last = min(first + a.block, a.hi)
            folder = root / "checks" / task
            folder.mkdir(exist_ok=True, parents=True)
            guard = folder / f"block_{first:03}.json"
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            tic = time.monotonic()
            env = evaluate.make_env(task)
            try:
                check = f.Packed(task, "joint")
                pre = probe(env, check, a.pod)
                db = check if a.group == "joint" else f.Packed(task, a.group)
                for i in range(first, last):
                    for setting in spec["settings"]:
                        out = root / setting / task
                        out.mkdir(exist_ok=True, parents=True)
                        path = out / f"case_{i:03}.json"
                        if path.exists():
                            assert f.read(path)["plan"] == lock
                            continue
                        if a.compare == "pulses":
                            r = {k: f.rollout(db, env, model, k, i, setting, cfg) for k in spec["kinds"]}
                            assert len({v["pair"] for v in r.values()}) == 1
                            assert all(
                                v["initial"] == v["reset"] and v["first"] == v["replay"] for v in r.values()
                            )
                            x = dict(plan=lock, task=task, setting=setting, i=i, scores=r)
                            hits = {k: v["first"] for k, v in r.items()}
                        else:
                            cache = CommonFrames(env)
                            early, scores = fork.paired(cache, db, model, i, setting, cfg)
                            if scores:
                                assert all(
                                    r["delta_max"] == 0 and r["first"] == r["replay"] for r in scores.values()
                                )
                            else:
                                assert early["first"] == early["replay"] > 0
                            x = dict(
                                plan=lock,
                                task=task,
                                prefix=early,
                                branches=scores,
                                reused=cache.hits,
                                maximum=cache.max_delta,
                            )
                            hits = {k: v["first"] for k, v in scores.items()} or dict(prefix=early["first"])
                        save_json(path, x)
                        print(task, setting, i, hits, round(time.monotonic() - tic, 2), flush=True)
                post = probe(env, check, a.pod)
                assert post["reference"] == pre["reference"]
                save_json(
                    guard,
                    dict(
                        plan=lock,
                        first=first,
                        last=last,
                        before=pre,
                        after=post,
                        seconds=time.monotonic() - tic,
                        peak=torch.cuda.max_memory_allocated(),
                    ),
                )
            finally:
                evaluate.close_env(env)
                del env


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pod", choices=["a100", "rtx"], required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--group", choices=["joint", "confirm"], default="joint")
    p.add_argument("--compare", choices=["all", "persist", "pulses"], default="all")
    p.add_argument("--samples", type=int, choices=[144, 384], default=144)
    p.add_argument("--limit", type=float, default=0.18)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int, default=16)
    a = p.parse_args()
    assert a.name.isidentifier() and 0 <= a.lo < a.hi <= 256 and 0 < a.block <= 256
    run(a)
