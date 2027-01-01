"""Use the precommitted development block of the new OMNI registry.
Only the evaluator sees the domain. The released search and proposed
controller use identical images, widths and random streams.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import data, evaluate
from fiberjepa import omni_v6

from . import omni_v12_continuation as method
from . import omni_v12_continuation_eval as fork
from . import omni_v12_foundation_eval as f
from . import omni_v12_isolated as isolated
from .omni_v12_cache import file_digest, save_json

REGISTRY = {
    "pusht": "55fd357eb1d3156e637efc93d19a31068c1c4ab347b7dcf87828cd7c879235dc",
    "reacher": "82d4e612eb1582dc93c11afda82737ce5a6d082228c5c7a0ae9e7b23802ae1ff",
    "tworoom": "d138c4c259c44339d56094007ba2ca30c4ffbfa42c38518f07e9cf8a4731d3df",
    "cube": "7616fcd98f4a9823b7d995338fe2ecf202e36f13480ccbd7d2be821763bc0f23",
}


class Unseen:
    def __init__(self, t):
        self.task = t
        p = f.BASE / f"results/multimodal/omni_v12/fresh/{t}.json"
        assert file_digest(p) == REGISTRY[t]
        r = f.read(p)
        assert r["archive"] == file_digest(Path(data.__file__)) and r["n"] == 192 and r["model"] == f.WEIGHT
        src = f.BASE / f"scratch/v12_unseen/{t}.npz"
        assert file_digest(src) == r["sha"]
        with np.load(src) as d:
            self.images = d["rgb"]
            self.axes = int(d["axes"])
            for name in ["row", "episode", "start"]:
                assert d[name].tolist() == r[name]
            self.fields = {k: d[k] for k in d.files if k not in ["row", "episode", "start", "rgb", "axes"]}
        assert self.images.shape == (384, 224, 224, 3)
        assert all(len(v) == 384 for v in self.fields.values())

    def select(self, i, setting):
        assert setting in ["standard", "cross"] and 0 <= i < 64
        j = i if setting == "standard" else i // 16 * 16 + (i + 7) % 16
        return j, self.images[i : i + 1].copy(), self.images[192 + j : 193 + j].copy()

    def configure(self, env, i, j):
        assert 0 <= i < 64 and 0 <= j < 64
        self._f = {k: {0: v[i], 25: v[192 + j]} for k, v in self.fields.items()}
        data.Archive.configure(self, env, 0, 25, 920103 + i)


def run(a):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.29)
    f.seed(8435)
    model = omni_v6.load(f.MODEL, sha256=f.WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    method.MODES[:] = ["reference", "persist"]
    cfg = dict(k_samples=a.samples, flow_samples=min(80, a.samples // 3), cem_rounds=3)
    folder = f.OUT.parent / "isolated" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(
        pod="rtx",
        tasks=f.TASKS,
        model=f.WEIGHT,
        device=torch.cuda.get_device_name(),
        cfg=cfg,
        code=file_digest(Path(__file__)),
        actor=file_digest(Path(method.__file__)),
        paired=file_digest(Path(fork.__file__)),
        pilot=file_digest(Path(f.__file__)),
        base=file_digest(Path(f.actor.__file__)),
        registry=REGISTRY,
        group="unseen",
        settings=["standard", "cross"],
        prefix=method.PREFIX,
        kinds=method.MODES,
        lo=a.lo,
        hi=a.hi,
        block=a.block,
        compare="persist",
        tests=file_digest(f.OUT.parent / "rgb_drift/rtx.json"),
    )
    dest = folder / "plan.json"
    if dest.exists():
        assert f.read(dest) == spec
    else:
        save_json(dest, spec)
    lock = file_digest(dest)
    for first in range(a.lo, a.hi, a.block):
        for task in f.TASKS:
            last = min(first + a.block, a.hi)
            checks = folder / "checks" / task
            checks.mkdir(exist_ok=True, parents=True)
            guard = checks / f"block_{first:03}.json"
            if guard.exists():
                assert f.read(guard)["plan"] == lock
                continue
            tic = time.monotonic()
            env = evaluate.make_env(task)
            try:
                check = f.Packed(task, "joint")
                pre = isolated.probe(env, check, "rtx")
                db = Unseen(task)
                for i in range(first, last):
                    for setting in spec["settings"]:
                        out = folder / setting / task
                        out.mkdir(exist_ok=True, parents=True)
                        path = out / f"case_{i:03}.json"
                        if path.exists():
                            assert f.read(path)["plan"] == lock
                            continue
                        early, scores = fork.paired(env, db, model, i, setting, cfg)
                        if scores:
                            assert all(
                                r["delta_max"] == 0 and r["first"] == r["replay"] for r in scores.values()
                            )
                            ref = scores["reference"]
                            alt = scores["persist"]
                            if not any(e["changed"] for e in alt["events"]):
                                for key in ["actions", "pictures", "first"]:
                                    assert ref[key] == alt[key]
                        else:
                            assert early["first"] == early["replay"] > 0
                        save_json(path, dict(plan=lock, task=task, prefix=early, branches=scores))
                        print(
                            task,
                            setting,
                            i,
                            {k: v["first"] for k, v in scores.items()} or dict(prefix=early["first"]),
                            round(time.monotonic() - tic, 2),
                            flush=True,
                        )
                post = isolated.probe(env, check, "rtx")
                assert post == pre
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
    p.add_argument("--name", required=True)
    p.add_argument("--samples", type=int, choices=[144, 384], default=384)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int, default=16)
    a = p.parse_args()
    assert a.name.isidentifier() and 0 <= a.lo < a.hi <= 64 and 0 < a.block <= 64
    run(a)
