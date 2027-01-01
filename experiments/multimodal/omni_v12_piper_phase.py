"""RGB-only trajectory interpolation baselines for simulated PiPER.
Inputs are a single front image at time zero and a library of public-teacher
demonstrations. They do not access the case, depth, joint state or camera model.
Never import hardware interfaces. The pilot is an open-loop analytic control.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from .omni_v12_piper_grid import build, digest, key, read, save


def features(img, background):
    delta = np.max(abs(img.astype(np.int16) - background), axis=2)
    y, x = np.where(delta > 15)
    if len(x) < 20:
        raise ValueError("No visible foreground")
    top = np.quantile(y, 0.02)
    band = x[y < top + 22]
    xy = np.array([np.median(band), top])
    colors = img[y, x].astype(float)
    # Colored object pixels and a top contour tolerate bottom-edge clipping.
    return np.r_[xy, np.mean(colors, 0), np.std(colors, 0), np.min(x), np.max(x)], int(
        y.max() >= img.shape[0] - 1
    )


def anchors(a):
    g = a[:, [6, 13]]
    ix = np.where(abs(np.diff(g, axis=0)).max(1) > 0.0002)[0]
    gap = np.diff(ix).argmax() + 1
    assert ix[gap] - ix[gap - 1] > 50
    return np.array([0, ix[0], ix[gap - 1] + 1, ix[gap], ix[-1] + 1, len(a) - 1])


def align(trajectories, weights, match):
    markers = np.stack([anchors(a) for a in trajectories])
    if not match:
        markers = markers[:, [0, -1]]
    # Stretch each segment to avoid increasing command slew rates.
    lengths = np.max(np.diff(markers, axis=1), axis=0)
    result = np.zeros((1 + int(lengths.sum()), trajectories[0].shape[1]))
    for seq, w, landmarks in zip(trajectories, weights, markers, strict=True):
        t = np.interp(np.arange(len(result)), np.r_[0, lengths.cumsum()], landmarks)
        i = np.floor(t).astype(int)
        ratio = (t - i)[:, None]
        result += w * ((1 - ratio) * seq[i] + ratio * seq[np.minimum(i + 1, len(seq) - 1)])
    return result


def convex(z, query):
    # Nonnegative local image-space reconstruction with a locality penalty.
    d = z - query
    mat = np.vstack([d.T, 20 * np.ones(len(z)), np.diag(0.08 + np.linalg.norm(d, axis=1) ** 2 * 0.24)])
    target = np.zeros(len(mat))
    target[d.shape[1]] = 20
    w = nnls(mat, target)[0]
    assert w.sum() > 0
    return w / w.sum()


class Library:
    def __init__(self, pairs):
        x, self.u = zip(*pairs, strict=True)
        self.bg = np.median(np.stack(x), 0).astype(np.int16)
        self.z = np.stack([features(a, self.bg)[0] for a in x])
        self.scale = np.array([22.0, 22.0, 18.0, 18.0, 18.0, 30.0, 30.0, 30.0, 55.0, 55.0])

    def act(self, img, variant):
        z, border = features(img, self.bg)
        dist = (self.z - z) / self.scale
        idx = np.linalg.norm(dist, axis=1).argsort()
        if variant == "nearest":
            return self.u[idx[0]].copy(), border
        ids = idx[:8]
        w = convex(self.z[ids, :2] / 22.0, z[:2] / 22.0)
        kept = ids[w > 0.005]
        w = w[w > 0.005]
        w /= w.sum()
        return align([self.u[i] for i in kept], w, variant == "phase"), border


def load_library(root):
    records = []
    checks = {}
    for row in read(root / "layout.json")["rows"]:
        if row["partition"] != "train":
            continue
        seed = row["seed"]
        f = root / f"replay/{seed}.npz"
        r = read(f.with_suffix(".json"))
        assert digest(f) == r["archive"] and r["layout"] == digest(root / "layout.json")
        # Simulator safety filter. Do not use success to choose training traces.
        if not r["safe"]:
            continue
        with np.load(f) as db:
            a = db["actions"]
            assert np.isfinite(a).all()
            anchors(a)
            checks[str(seed)] = digest(f)
            records.append((db["initial"], a))
    return Library(records), checks


def step(a, done):
    from r2s2r.policies.code_policy.interfaces import Action

    return Action(
        joint_targets={"left": a[:6].copy(), "right": a[7:13].copy()},
        gripper_targets={"left": float(a[6]), "right": float(a[13])},
        hold=done,
        done=done,
        metadata={},
    )


def rollout(env, limit, seed, policy, variant):
    obs = env.reset("research", seed)
    x = obs.cameras["front"].rgb.copy()
    tic = time.perf_counter()
    if variant == "teacher":
        from policies.qwen_pickbin import build_policy

        teacher = build_policy(env.task_info())
        teacher.reset(env.task_info())
        border = None
    else:
        plan, border = policy.act(x, variant)
        assert np.isfinite(plan).all() and plan.shape[1] == 14
    ms = 1000 * (time.perf_counter() - tic)
    for t in range(limit):
        action = teacher.act(obs) if variant == "teacher" else step(plan[t], t == len(plan) - 1)
        obs, done = env.step(action)
        if done:
            break
    if variant == "teacher":
        teacher.close()
    grade = env.grade()
    return dict(
        input=key(x),
        success=bool(grade.success),
        safe=bool(grade.safety_passed),
        steps=t + 1,
        planning_ms=ms,
        border=border,
    )


def run(a):
    cfg = read(a.out / "layout.json")
    policy, checks = load_library(a.out)
    settings = dict(
        source=digest(Path(__file__)),
        split=digest(a.out / "layout.json"),
        replay=checks,
        primary="phase vs nearest",
        partition=a.split,
        arms=a.arms,
    )
    dest = a.out / a.split
    dest.mkdir(exist_ok=True)
    lock = dest / f"plan_{a.case}.json"
    if lock.exists():
        assert read(lock) == settings
    else:
        save(lock, settings)
    print("locked", len(checks), a.case)
    env, limit = build(a.task, cfg)
    try:
        for c in cfg["rows"]:
            if c["partition"] != a.split or c["source_case"] != a.case:
                continue
            seed = c["seed"]
            f = dest / f"layout_{seed}.json"
            if f.exists():
                assert read(f)["plan"] == digest(lock)
                continue
            scores = {v: rollout(env, limit, seed, policy, v) for v in a.arms}
            assert len(set(r["input"] for r in scores.values())) == 1
            save(f, dict(seed=seed, case=a.case, plan=digest(lock), results=scores))
            print(seed, [(k, int(r["success"]), int(r["safe"])) for k, r in scores.items()])
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", type=int, required=True)
    p.add_argument("--split", choices=["dev", "test", "yaw"], default="dev")
    p.add_argument("--arms", nargs="+", default=["nearest", "plain", "phase", "teacher"])
    run(p.parse_args())
