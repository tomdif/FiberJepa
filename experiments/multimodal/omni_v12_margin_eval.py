"""New paired starts and three shared transition fits in live physics.

The task is to reach an independently generated goal image with 16
commands after 16 shared history commands. No native OGBench success
is inferred. The reference trajectory and simulator are evaluation only.
"""

import random
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import cv2
import gymnasium as gym
import numpy as np
import ogbench  # noqa: F401
import torch

from . import omni_v12_margin_policy as policy
from . import omni_v12_track_eval as track
from .omni_v12_cache import file_digest, save_json

nine = track.nine
f = nine.f
OUT = nine.OUT.parent / "margin"
TASKS = ["visual-antmaze-medium-v0", "visual-cube-single-v0", "visual-scene-v0", "visual-puzzle-3x3-v0"]
N = 40
SEED = 1786097
FITS = [42, 3072, 3073]
KINDS = ["random", "v10"] + [f"{kind}_{s}" for kind in ("nine", "margin") for s in FITS]


class Invalid(Exception):
    pass


def starts(i, j):
    keys = np.random.SeedSequence([SEED, i, j]).generate_state(7)
    return list(map(int, keys))


def render(env, seq, frames, key, diag):
    for a in seq:
        x, _, done, cut, _ = env.step(a.copy())
        key += a.tobytes()
        if done or cut:
            raise Invalid("episode ended before comparison")
    assert x.shape == (64, 64, 3) and x.dtype == np.uint8
    if key in frames:
        delta = abs(frames[key].astype(np.int16) - x)
        diag["peak"] = max(diag["peak"], int(delta.max()))
        diag["mean"] = max(diag["mean"], float(delta.mean()))
        diag["shared"] += 1
        if delta.max() > 1 or delta.mean() >= 0.01:
            raise Invalid("common history image drift")
    else:
        frames[key] = x.copy()
    return frames[key], key


def begin(env, episode, keys, hist, cache, diag):
    random.seed(keys[0])
    np.random.seed(keys[0])
    # Some resets instantiate a new Gym Box for every stabilization sample.
    # Seed those temporary draws as well as the environment itself.
    previous = gym.spaces.Box.sample
    draw = np.random.default_rng(keys[0])

    def sample(box, *a, **kw):
        box.seed(int(draw.integers(0, 2**31)))
        return previous(box, *a, **kw)

    with patch.object(gym.spaces.Box, "sample", sample):
        x, _ = env.reset(seed=keys[0], options={"task_id": 1 + episode % 5})
    if b"" not in cache:
        cache[b""] = x.copy()
    diff = abs(cache[b""].astype(np.int16) - x)
    diag["peak"] = max(diag["peak"], int(diff.max()))
    diag["mean"] = max(diag["mean"], float(diff.mean()))
    if diff.max() > 1 or diff.mean() >= 0.01:
        raise Invalid("common start drift")
    out = [cache[b""]]
    key = b""
    for u in hist:
        y, key = render(env, u, cache, key, diag)
        out.append(y)
    return out, key


def trial(env, net, ssl, heads, i, j):
    def encode(images):
        imgs = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR) for x in images])
        return net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(imgs))[1]).float()

    keys = starts(i, j)
    d = env.action_space.shape[0]
    assert 1 <= d <= 8 and np.all(env.action_space.high == 1) and np.all(env.action_space.low == -1)
    hist = policy.paths(keys[1])[0]
    hist[:, :, d:] = 0.0
    secret = policy.paths(keys[2])[0, :, :, :d]
    cache = {}
    diag = dict(peak=0, mean=0.0, shared=0)
    doc = dict(keys=keys, i=i, j=j, d=d, diag=diag)
    try:
        history, key = begin(env, i, keys, hist[:, :, :d], cache, diag)
        goal, _ = render(env, secret.reshape(16, d), cache, key, diag)
        initial = encode(history)
        target = encode([goal])

        def error(y, z):
            return dict(
                image=f.sha(y),
                pixels=float(np.square((y.astype(float) - goal) / 255).mean()),
                latent=float((z - target).square().mean()),
            )

        doc.update(start=error(history[-1], initial[-1:]), history=f.sha(np.stack(history)), goal=f.sha(goal))
        mask = initial.new_zeros(1, 8)
        mask[:, :d] = 1
        results = {}
        for k in KINDS:
            _, key = begin(env, i, keys, hist[:, :, :d], cache, diag)
            actions = hist.copy()
            memory = initial
            events = []
            for t in range(4):
                options = policy.pool(keys[3 + t], actions[-1], d)[:, : 4 - t]
                assert not np.any(np.all(options[:, :1, :, :d] == secret[None, t : t + 1], axis=(1, 2, 3)))
                if k == "random":
                    selected = 0
                    stats = {}
                else:
                    selected, stats = policy.predict(
                        net,
                        heads[k],
                        memory,
                        target,
                        torch.from_numpy(actions).cuda(),
                        torch.from_numpy(options).cuda(),
                        mask,
                    )
                cmd = options[selected, 0].copy()
                y, key = render(env, cmd[:, :d], cache, key, diag)
                z = encode([y])
                memory = torch.cat([memory[1:], z], 0)
                actions = np.concatenate([actions[1:], cmd[None]], 0)
                events.append(dict(choice=selected, action=cmd.tolist(), **stats, **error(y, z)))
            results[k] = events
        doc["rows"] = results
    except Invalid as issue:
        doc["rejected"] = str(issue)
    return doc


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    f.seed(8435)
    net, ssl = nine.held.get.load()
    start, hash1 = nine.load()
    heads = {"v10": (None, False)}
    for s in FITS:
        for k in ["nine", "margin"]:
            heads[f"{k}_{s}"] = (start[f"matched_{s}"], k == "margin")
    book = dict(
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(policy.__file__)),
        readers=[file_digest(Path(src.__file__)) for src in (nine, track)],
        base=file_digest(Path(policy.earlier.__file__)),
        weights=[hash1[f"matched_{s}"] for s in FITS],
        fits=FITS,
        model=nine.held.get.WEIGHT,
        versions={name: version(name) for name in ["ogbench", "gymnasium", "mujoco"]},
        tasks=TASKS,
        n=N,
        seed=SEED,
        kinds=KINDS,
        candidates=32,
        criterion="Fresh starts. Main contrast nine-source strict rule minus v10 using final pixel MSE. Repeat across three fits with the same initial backbone. Secondary adds an action advantage test using earlier history residuals. Report each environment, paired wins and losses, latent MSE, steps, overhead and exact image checks. No evidence from incomplete panels. Exclude all policies on a shared image mismatch over one intensity level or mean at least 0.01 or early termination. Include time for common 16-command calibration and charge all restarts. Sixteen further commands for control. Same starting states across fits and arms. No native OGBench conclusion.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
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
            tic = time.monotonic()
            for i in range(N):
                dest = folder / f"case_{i:03}.json"
                if dest.exists():
                    assert f.read(dest)["plan"] == lock
                    continue
                t = time.monotonic()
                data = trial(env, net, ssl, heads, i, j)
                save_json(dest, dict(plan=lock, task=name, seconds=time.monotonic() - t, **data))
                if (i + 1) % 5 == 0:
                    print(name, i + 1, round(time.monotonic() - tic, 1), flush=True)
        finally:
            env.close()
            for key, obj in tuple(vars(env.unwrapped).items()):
                if key.endswith("renderer") and hasattr(obj, "close"):
                    obj.close()


if __name__ == "__main__":
    run()
