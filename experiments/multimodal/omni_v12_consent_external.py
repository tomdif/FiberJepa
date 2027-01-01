"""No supplied history. Use the same image-based planner on fresh goals."""

import argparse
import os
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import ogbench  # noqa: F401
import torch

from . import omni_v12_consent_policy as policy
from . import omni_v12_margin_eval as replay
from . import omni_v12_track_eval as track
from .omni_v12_cache import file_digest, save_json

nine = track.nine
f = nine.f
OUT = nine.OUT.parent / "consent_external"
TASKS = ["visual-antmaze-medium-v0", "visual-cube-single-v0", "visual-scene-v0", "visual-puzzle-3x3-v0"]
N = 20
SEED = 243579209
KINDS = ["open", "nine", "consensus", "progress"]
FITS = [42, 3072, 3073]


def trial(env, net, ssl, head, i, j):
    keys = np.random.SeedSequence([SEED, i, j]).generate_state(7).tolist()
    d = env.action_space.shape[0]
    assert 1 <= d <= 8 and np.all(env.action_space.high == 1) and np.all(env.action_space.low == -1)
    cache = {}
    diag = dict(peak=0, mean=0.0, shared=0)
    doc = dict(keys=keys, i=i, j=j, d=d, diag=diag)

    def image(x):
        return cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR)[None]

    def encode(x):
        return net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(image(x)))[1])

    def start():
        obs, key = replay.begin(env, i, keys, [], cache, diag)
        return obs[0], key

    def generate(a, b):
        _, key = start()
        u = np.concatenate([policy.motion.paths(keys[q])[0].reshape(16, 8) for q in [a, b]])[:, :d]
        return replay.render(env, u, cache, key, diag)[0]

    try:
        goal = generate(1, 2)
        x, _ = start()
        target = encode(goal)

        def error(y, z):
            return dict(
                image=f.sha(y),
                pixels=float(np.square((y.astype(float) - goal) / 255).mean()),
                latent=float((z.float() - target.float()).square().mean()),
            )

        doc.update(start=error(x, encode(x)), goal=f.sha(goal))
        results = {}
        common = []
        for k in KINDS:
            x, key = start()
            if k == "nine":
                agent = policy.joint.Planner(net, ssl, k, head[0], keys[6], budget=32)
            else:
                agent = policy.Planner(net, ssl, k, head, keys[6], budget=32)
            events = []
            for t in range(8):
                torch.manual_seed(keys[5] + 4 * t)
                action = agent.plan(image(x), image(goal), d)[0]
                if t < 4:
                    if k == "open":
                        common.append(action.copy())
                    else:
                        np.testing.assert_array_equal(action, common[t])
                x, key = replay.render(env, action, cache, key, diag)
                item = agent.events[-1]
                events.append(dict(**item, action=action.tolist(), **error(x, encode(x))))
            results[k] = events
        doc["rows"] = results
    except replay.Invalid as issue:
        doc["rejected"] = str(issue)
    return doc


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    shard = parser.parse_args().shard
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    f.seed(8435)
    net, ssl = nine.held.get.load()
    start, hash1 = nine.load()
    head = [start[f"matched_{s}"] for s in FITS]
    book = dict(
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        readers=[file_digest(Path(src.__file__)) for src in (nine, track)],
        dependencies={
            v: file_digest(Path(w.__file__))
            for v, w in dict(
                joint_policy=policy.joint,
                recourse=policy.base,
                margin_policy=policy.joint.margin,
                reach_policy=policy.motion,
                margin_eval=replay,
            ).items()
        },
        heads=[hash1[f"matched_{s}"] for s in FITS],
        fits=FITS,
        shards=4,
        threads=os.environ["LP_NUM_THREADS"],
        model=nine.held.get.WEIGHT,
        versions={name: version(name) for name in ["ogbench", "gymnasium", "mujoco"]},
        tasks=TASKS,
        n=N,
        seed=SEED,
        kinds=KINDS,
        candidates=32,
        criterion="Complete 20 fresh starts on all four groups. Use a CPU renderer for every RGB view. No provided history, identical first 16 commands from original open search, all commands paid. Primary is final RGB MSE after 32 commands using consensus versus open. Also run progress guard and nine-source switch. Charge model calls and keep each goal separate. Drop entire trial on shared-image drift over one intensity level or mean at least 0.01, or early termination. Also check exact reproduction on all shared histories. No native success claim. No promotion with regressions, missing or unresolved image checks.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / f"plan_{shard}.json"
    if path.exists():
        assert f.read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for j, name in enumerate(TASKS):
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        env = gym.make(name)
        try:
            env.reset(seed=3141777, options={"task_id": 1})
            from OpenGL import GL

            GL.glGetError()
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            assert "llvmpipe" in renderer
            tic = time.monotonic()
            for i in range(shard, N, 4):
                dest = folder / f"case_{i:03}.json"
                if dest.exists():
                    assert f.read(dest)["plan"] == lock
                    continue
                t = time.monotonic()
                data = trial(env, net, ssl, head, i, j)
                save_json(
                    dest, dict(plan=lock, renderer=renderer, task=name, seconds=time.monotonic() - t, **data)
                )
                print(shard, name, i, round(time.monotonic() - tic, 1), flush=True)
        finally:
            env.close()
            for key, obj in tuple(vars(env.unwrapped).items()):
                if key.endswith("renderer") and hasattr(obj, "close"):
                    obj.close()


if __name__ == "__main__":
    run()
