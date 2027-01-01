"""Offline registry and live simulation for OMNI. Model loaded once.
Test the same policy on all four tasks. The runner performs setup and grading.
Use independent search random numbers per case, replay all issued commands.
"""

import argparse
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import data, evaluate
from fiberjepa import omni_v5, omni_v6

from . import omni_v12_foundation_actor as actor
from .omni_v12_cache import file_digest, save_json

BASE = Path("scratch/v12_foundation")
SOURCE = BASE / "results/multimodal/omni_v12/foundation"
OUT = Path("results/multimodal/omni_v12/transfer")
TASKS = ["pusht", "reacher", "tworoom", "cube"]
MODEL = BASE / "models/multimodal/fiber_v6_omni.pt"
WEIGHT = "8ba22a1136595c4f87b84160106de810247dc3db803376c7ee3d25c8cc9db8e4"


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def read(f):
    return json.loads(f.read_text())


class Packed:
    def __init__(self, task, group):
        self.task = task
        spec = read(SOURCE / (task + ".json"))
        assert spec["archive"] == file_digest(Path(data.__file__))
        part = spec["parts"][group]
        f = BASE / f"scratch/v12_registry/{task}_{group}.npz"
        assert file_digest(f) == part["sha"] and not part["overlap_with_v10"]
        reg = part["registry"]
        with np.load(f) as z:
            self.fields = {k: z[k] for k in z.files}
        for field in ["row", "episode", "start"]:
            assert self.fields[field].tolist() == reg[field]
        self.images = self.fields["rgb"]
        assert self.images.shape == (512, 224, 224, 3)
        assert sha(self.images[:256]) == reg["initial"] and sha(self.images[256:]) == reg["goal"]
        self.axes = int(self.fields["axes"])

    def configure(self, env, i, j):
        # Delegate initialization to the actual archive method with compact row indices.
        class Rows:
            def __init__(self, table):
                self.table = table

            def __getitem__(self, r):
                assert r in (0, 25)
                return self.table[i if r == 0 else j + 256]

        self._f = {k: Rows(y) for k, y in self.fields.items()}
        data.Archive.configure(self, env, 0, 25, 920103 + i)

    def select(self, i, setting):
        # Derange within 16 per block so a subsequent extension preserves all earlier pairs.
        j = i if setting == "standard" else i // 16 * 16 + (i + 7) % 16
        return j, self.images[i : i + 1].copy(), self.images[j + 256 : j + 257].copy()


def seed(r):
    random.seed(r)
    np.random.seed(r)
    torch.manual_seed(r)


def rollout(db, env, net, kind, i, setting, cfg):
    j, x, g = db.select(i, setting)
    rng = 125900 + i
    seed(rng)
    db.configure(env, i, j)
    key = sha(np.concatenate([x, g]))
    initial = sha(env.render())
    agent = actor.OmniTransfer(net, variant=kind, **cfg)
    done = False
    tape = []
    ms = []
    pictures = []
    for t in range(0, 50, 4):
        if t:
            x = env.render()[None]
        pictures.append(sha(x))
        # Matched independent streams even if the two effective horizons differ.
        torch.manual_seed(17119991 + 100 * i + t)
        tic = time.monotonic()
        act = agent.plan(x, g, db.axes)
        ms.append((time.monotonic() - tic) * 1000)
        assert act.shape == (1, 4, db.axes) and np.isfinite(act).all() and abs(act).max() <= 1.0
        for u in act[0, : min(4, 50 - t)]:
            tape.append(u.tolist())
            _, _, done, trunc, _ = env.step(u.astype(np.float64))
            assert not trunc
            if done:
                break
        if done:
            break
    seed(rng)
    db.configure(env, i, j)
    reset = sha(env.render())
    replay = 0
    for step, u in enumerate(tape, 1):
        _, _, hit, trunc, _ = env.step(np.asarray(u, dtype=np.float64))
        assert not trunc
        if hit:
            replay = step
            break
    return dict(
        i=i,
        j=j,
        kind=kind,
        initial=initial,
        reset=reset,
        pair=key,
        pictures=pictures,
        actions=tape,
        first=len(tape) if done else 0,
        replay=replay,
        ms=ms,
    )


def main(a):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.31)
    cv2.setNumThreads(1)
    seed(8435)
    model = omni_v6.load(MODEL, sha256=WEIGHT, device="cuda", attach_ssl=True).model
    model._ssl.load_vision()
    model.eval().requires_grad_(False)
    cfg = dict(k_samples=a.samples, flow_samples=min(80, a.samples // 3), cem_rounds=3)
    plan = dict(
        tasks=TASKS,
        model=WEIGHT,
        code=file_digest(Path(__file__)),
        planner=file_digest(Path(actor.__file__)),
        env=file_digest(Path(evaluate.__file__)),
        library=[file_digest(Path(m.__file__)) for m in (omni_v5, omni_v6, data)],
        versions={
            k: importlib.metadata.version(k)
            for k in ["torch", "transformers", "stable-worldmodel", "gymnasium", "pymunk", "mujoco", "numpy"]
        },
        registry={k: file_digest(SOURCE / (k + ".json")) for k in TASKS},
        group=a.group,
        kinds=a.kinds,
        settings=a.settings,
        cfg=cfg,
        device=torch.cuda.get_device_name(),
        purpose="Balanced four-domain development screen on previously published start lists. Fixed frozen v6 using its shared v5 control path. One environment at a time and 50 commands per task, every four commands a new observation. Both hit by 25 and hit by 50. Compared to unmodified proposals. No task identifier to policy.",
    )
    root = OUT / a.name
    root.mkdir(parents=True, exist_ok=True)
    f = root / "plan.json"
    if f.exists():
        assert read(f) == plan
    else:
        save_json(f, plan)
    lock = file_digest(f)
    banks = {k: Packed(k, a.group) for k in TASKS}
    envs = {k: evaluate.make_env(k) for k in TASKS}
    try:
        for i in range(a.lo, a.hi):
            for setting in a.settings:
                for task in TASKS:
                    ds = banks[task]
                    dest = root / setting / task
                    dest.mkdir(parents=True, exist_ok=True)
                    file = dest / f"case_{i:03}.json"
                    if file.exists():
                        assert read(file)["plan"] == lock
                        continue
                    rec = {k: rollout(ds, envs[task], model, k, i, setting, cfg) for k in a.kinds}
                    assert len({r["pair"] for r in rec.values()}) == 1
                    save_json(file, dict(plan=lock, setting=setting, task=task, i=i, scores=rec))
                    print(
                        i,
                        setting,
                        task,
                        [(k, v["first"], v["replay"], round(sum(v["ms"]))) for k, v in rec.items()],
                        flush=True,
                    )
    finally:
        for e in envs.values():
            evaluate.close_env(e)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=["joint", "confirm"], default="joint")
    p.add_argument("--name", required=True)
    p.add_argument("--samples", type=int, default=144)
    p.add_argument("--kinds", nargs="+", choices=actor.VARIANTS, default=actor.VARIANTS)
    p.add_argument("--settings", nargs="+", choices=["standard", "cross"], default=["standard", "cross"])
    p.add_argument("--lo", type=int, default=0)
    p.add_argument("--hi", type=int, default=16)
    a = p.parse_args()
    assert a.name.isidentifier() and 0 <= a.lo < a.hi <= 256 and a.samples >= 144
    main(a)
