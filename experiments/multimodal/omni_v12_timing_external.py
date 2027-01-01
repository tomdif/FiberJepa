"""Replaying exactly the same controls in different orders in four environments."""

import argparse
import os
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_orders_match as shared
from . import omni_v12_paired_external as prior
from .omni_v12_cache import file_digest, save_json

OUT = prior.OUT.parent / "timing_external"
CACHE = Path("scratch/v12_timing_external")
SEED = 28530191
BUDGET = 16
N = 64
WORKERS = 6
TASKS = prior.TASKS
read = prior.read
rt = prior.rt
gym = prior.gym


def compare(env, i, j):
    keys = np.random.SeedSequence([SEED, i, j]).generate_state(3).tolist()
    d = env.action_space.shape[0]
    assert 1 <= d <= 8 and np.all(env.action_space.high == 1) and np.all(env.action_space.low == -1)
    counter = prior.Counter(env)
    cache = {}
    diag = dict(peak=0, mean=0.0, shared=0)
    doc = dict(i=i, j=j, axes=d, keys=keys, diag=diag)
    frames = []
    streams = []
    for k in keys[1:]:
        seq = (
            np.random.default_rng(k)
            .uniform(-1, 1, (4, 8))
            .astype(np.float32)
            .repeat([2, 6, 5, 3], axis=0)[:, :d]
        )
        streams.extend([seq, seq[::-1].copy()])
    try:
        for u in streams:
            x, key = rt.begin(counter, i, keys, [], cache, diag)
            if not frames:
                frames.append(x[0].copy())
            y, _ = rt.render(counter, u, cache, key, diag)
            frames.append(y.copy())
        assert len(frames) == 5
        doc.update(hashes=[prior.s.sha(v) for v in frames], commands=prior.s.sha(np.stack(streams)))
    except rt.Invalid as e:
        doc["reject"] = str(e)
        frames = []
    doc.update(resets=counter.resets, steps=counter.actions)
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
    fits = file_digest(shared.OUT / "plan.json")
    hashes = read(shared.OUT / "plan.json")["weights"]
    assert len(hashes) == 9 and shared.SEEDS == [42, 3072, 3073]
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    path = OUT / f"plan_{w}.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        evaluator=file_digest(Path(shared.__file__)),
        architecture=file_digest(Path(shared.model.__file__)),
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
        criterion="All 64 new reset seeds per simulator, four target motions, two pairs of opposite playback order. New asymmetric hold times of 2,6,5,3 commands on four random vectors. No intermediate images. Compare Ordered and Ordinary models across three training fits. Primary measurement is the fraction recognizing the action order within each pair across all four sources. Secondary is four-way accuracy. Also report Change. Score all groups and account for interaction costs. No selection or promotion from this outcome.",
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
                row, frames = compare(env, i, j)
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
