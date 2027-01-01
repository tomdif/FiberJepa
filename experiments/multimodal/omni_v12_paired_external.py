"""Do alternative-goal updates transfer across simulators and goal motion families?"""

import argparse
import os
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_paired_direct as policy
from . import omni_v12_plateau_external as prior
from .omni_v12_cache import file_digest, save_json

gym = prior.gym
rt = prior.replay
s = policy.fit.parent.branch.s
read = s.read
OUT = prior.OUT.parent / "paired_external"
CACHE = Path("scratch/v12_paired_external")
TASKS = prior.TASKS
N = 48
SEED = 13952201
WORKERS = 8
BUDGET = 24


class Counter:
    def __init__(self, env):
        self.env = env
        self.actions = 0
        self.resets = 0

    def reset(self, *args, **kwargs):
        self.resets += 1
        return self.env.reset(*args, **kwargs)

    def step(self, a):
        self.actions += 1
        return self.env.step(a)


def image(x):
    return cv2.resize(x, (112, 112), interpolation=cv2.INTER_LINEAR)


def drive(env, i, keys, cache, diag, d, goal, model):
    x, key = rt.begin(env, i, keys, [], cache, diag)
    x = x[0]
    if model is not None:
        z, target = model.encoder(torch.from_numpy(np.stack([image(x), image(goal)])).cuda()).split(1)
        last = z.new_zeros(1, 4, 8)
        mask = z.new_zeros(1, 8)
        mask[:, :d] = 1
        previous = z
    tape = []
    for j in range(BUDGET // 4):
        if model is None:
            u = np.zeros((4, d), np.float32)
        else:
            visible = z.new_full((1, 1), float(j > 0))
            last = model(previous, z, target, last, mask, visible, "chord")
            u = last[0, :, :d].contiguous().cpu().numpy()
            assert np.abs(u).max() <= 1.0
        x, key = rt.render(env, u, cache, key, diag)
        tape.append(u)
        if model is not None and j + 1 < BUDGET // 4:
            previous, z = z, model.encoder(torch.from_numpy(image(x)[None]).cuda())
    return x, np.concatenate(tape)


def compare(env, models, i, j):
    keys = np.random.SeedSequence([SEED, i, j]).generate_state(4).tolist()
    d = env.action_space.shape[0]
    assert 1 <= d <= 8 and np.all(env.action_space.high == 1) and np.all(env.action_space.low == -1)
    counter = Counter(env)
    cache = {}
    diag = dict(peak=0, mean=0.0, shared=0)
    doc = dict(i=i, j=j, axes=d, keys=keys, diag=diag)
    frames = []
    try:
        for a in (1, 2):
            x, key = rt.begin(counter, i, keys, [], cache, diag)
            if a == 1:
                frames.append(x[0].copy())
            # Fresh commands with distinct, unrelated plateaus. No
            # interpolation, sign-paired structure or warm history.
            u = (
                np.random.default_rng([keys[a], keys[3]])
                .uniform(-1.0, 1.0, (3, 8))
                .astype(np.float32)
                .repeat(8, axis=0)[:, :d]
            )
            goal, _ = rt.render(counter, u, cache, key, diag)
            frames.append(goal.copy())
        zero, _ = drive(counter, i, keys, cache, diag, d, None, None)
        frames.append(zero.copy())
        results = {}
        for seed, variants in models.items():
            trials = {}
            for name, model in variants.items():
                actions = []
                for target in frames[1:3]:
                    outcome, tape = drive(counter, i, keys, cache, diag, d, target, model)
                    frames.append(outcome.copy())
                    actions.append(tape)
                trials[name] = np.stack(actions).tolist()
            results[str(seed)] = trials
        assert len(frames) == 22
        doc.update(results=results, hashes=[s.sha(x) for x in frames])
    except rt.Invalid as exc:
        doc.update(reject=str(exc))
        frames = []
    doc.update(steps=counter.actions, resets=counter.resets)
    return doc, frames


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", required=True, choices=range(WORKERS), type=int)
    w = p.parse_args().worker
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    models = {}
    hashes = {}
    fits = {}
    for seed in policy.fit.SEEDS:
        policy.configure(seed)
        models[seed], hashes[str(seed)] = policy.load()
        fits[str(seed)] = file_digest(policy.FITS / "plan.json")
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    path = OUT / f"plan_{w}.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        controller=file_digest(Path(policy.__file__)),
        architecture=file_digest(Path(policy.policy.__file__)),
        source=file_digest(Path(prior.__file__)),
        reader=file_digest(Path(rt.__file__)),
        versions={k: version(k) for k in ["mujoco", "gymnasium", "ogbench"]},
        seed=SEED,
        workers=WORKERS,
        threads=os.environ["LP_NUM_THREADS"],
        n=N,
        budget=BUDGET,
        tasks=TASKS,
        fit=fits,
        weights=hashes,
        criterion="All three training seeds and all models unchanged. Forty-eight new resets per OGBench environment, two reachable targets per reset, independent uniform commands held for eight steps per block. Controllers receive no target commands. Primary contrast Absolute minus Replay on final RGB MSE at step 24, conditioned on these three seeds. Also compare with Chord and zeros and compare the benefit of correct versus permuted target assignments. Discard the complete comparison on termination or drift over 1 count or mean at least .01, reporting all attrition and cost. Report seeds and environments separately, pair whole resets. These are visual reachability tests, not native success. No model selection on the results.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    print("sealed", w, lock, flush=True)
    for j, task in enumerate(TASKS):
        folder = OUT / task
        folder.mkdir(exist_ok=True)
        env = gym.make(task)
        try:
            env.reset(seed=3141777, options={"task_id": 1})
            from OpenGL import GL

            GL.glGetError()
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            assert "llvmpipe" in renderer
            tic = time.monotonic()
            for i in range(w, N, WORKERS):
                dest = folder / f"case_{i:03}.json"
                raw = CACHE / f"{j}_{i:03}.npz"
                if dest.exists():
                    r = read(dest)
                    assert r["plan"] == lock and ("reject" in r or file_digest(raw) == r["sha"])
                    continue
                t = time.monotonic()
                row, frames = compare(env, models, i, j)
                if frames:
                    assert not raw.exists()
                    tmp = raw.with_suffix(".part.npz")
                    np.savez_compressed(tmp, rgb=np.stack(frames))
                    tmp.rename(raw)
                    row["sha"] = file_digest(raw)
                save_json(
                    dest, dict(task=task, plan=lock, renderer=renderer, seconds=time.monotonic() - t, **row)
                )
                print(
                    w, j, i, "discard" if not frames else "ok", round(time.monotonic() - tic, 1), flush=True
                )
        finally:
            env.close()
            for key, obj in tuple(vars(env.unwrapped).items()):
                if key.endswith("renderer") and hasattr(obj, "close"):
                    obj.close()


if __name__ == "__main__":
    run()
