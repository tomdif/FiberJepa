"""Visual rhythmic-action identification for AntMaze, using extra simulator interactions.

Learn a dense two-axis visual coordinate on the textured ground, then fit a
distribution of effects for periodic command sequences. The texture prior is
specific to this camera. Calibration never sees proprioception, rewards,
positions or task goals. Evaluation uses the v10 adjacent-goal harness.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import omni_v10_antmaze_local_gait_test as local
from .omni_v12_cache import file_digest, save_json


def get_encoder(images):
    # Most common single-channel value in the training video identifies a
    # broad low-texture surface. Fit local texture gradients from that support.
    x = images.astype(np.int16)
    freq = np.stack([np.bincount(x[..., i].ravel(), minlength=256) for i in range(3)])
    channel, mode = np.unravel_index(freq.argmax(), freq.shape)
    dynamic = [i for i in range(3) if i != channel]
    ok = x[..., channel] == mode
    slopes = []
    for ax in [1, 2]:
        a, b = np.arange(48), np.arange(48) + 16
        mask = ok.take(a, axis=ax) & ok.take(b, axis=ax)
        delta = x.take(b, axis=ax) - x.take(a, axis=ax)
        slopes.append(np.median(delta[mask][:, dynamic], axis=0) / 16.0)
    if abs(np.linalg.det(slopes)) < 0.05:
        raise ValueError("not an identifiable color plane")
    return dict(channel=int(channel), mode=int(mode), dynamic=dynamic, slopes=np.array(slopes).tolist())


class Vision:
    def __init__(self, spec):
        self.spec = spec
        self.bias = (np.indices((64, 64)).transpose(1, 2, 0) - 31.5) @ np.array(spec["slopes"])

    def __call__(self, im):
        x = np.asarray(im)
        if x.shape != (64, 64, 3):
            raise ValueError(x.shape)
        mask = np.abs(x[..., self.spec["channel"]].astype("int16") - self.spec["mode"]) <= 1
        if mask.sum() < 80:
            raise ValueError("insufficient texture")
        return np.median(x[mask][:, self.spec["dynamic"]] - self.bias[mask], axis=0)


def actions(seed, n, steps):
    rng = np.random.default_rng(seed)
    periods = rng.integers(4, 11, size=(n, 1, 1))
    phase = rng.uniform(-np.pi, np.pi, size=(n, 1, 8))
    seq = np.sin(phase + np.arange(steps)[None, :, None] * (2 * np.pi / periods))
    return np.clip(seq, -1, 1).astype(np.float32)


def collect(env, a, eye, bank):
    out = a.out / "replay"
    out.mkdir(exist_ok=True)
    rows = []
    for i, gait in enumerate(bank):
        p = out / f"gait_{i:03}.json"
        if p.exists():
            rows.append(json.loads(p.read_text()))
            continue
        trials = []
        for rep in range(a.reps):
            seed = 1300000 + rep * 1000 + i
            np.random.seed(seed)
            env.action_space.seed(seed)
            obs, _ = env.reset(seed=seed)
            seq = [eye(obs)]
            for j, u in enumerate(gait[:48]):
                obs, _, term, trunc, _ = env.step(u)
                if term or trunc:
                    break
                if (j + 1) % 8 == 0:
                    seq.append(eye(obs))
            trials.append((np.stack(seq) - seq[0]).tolist())
        row = dict(gait=i, visual_displacement=trials)
        save_json(p, row)
        rows.append(row)
        if i % 10 == 0:
            print("calibration", i, flush=True)
    return rows


def fit(rows):
    e = np.full((len(rows), len(rows[0]["visual_displacement"]), 6, 2), np.nan)
    for i, row in enumerate(rows):
        for j, x in enumerate(row["visual_displacement"]):
            e[i, j, : len(x) - 1] = x[1:]
    # A tied action embedding predicts the first 8..48 step displacement.
    # Reject incomplete commands and discount unstable programs.
    if not np.isfinite(e).all():
        raise ValueError("short training trajectory")
    return np.median(e, axis=1), np.mean(np.linalg.norm(e - e.mean(1, keepdims=True), axis=-1), 1)


def select(delta, displacements, instability, length):
    idx = length // 8 - 1
    gap = np.linalg.norm(delta - displacements[:, idx], axis=-1)
    return int(np.argmin(gap + 0.32 * instability[:, idx]))


def evaluate(env, a, eye, bank, means, spread):
    rows = []
    for task in range(1, 6):
        spec = env.unwrapped.task_infos[task - 1]
        nxt = local.shortest_next_cells(
            env.unwrapped.maze_map, tuple(spec["init_ij"]), tuple(spec["goal_ij"])
        )
        for rep in range(4):
            seed = 96000 + task * 100 + rep
            goal, center = local.render_adjacent_cell_goal_rgb(env, task, seed, nxt[0])
            obs, _, st = local.paired_reset(env, task, seed)

            def sha(x):
                return hashlib.sha256(x.tobytes()).hexdigest()

            g = eye(goal)
            data = {}
            for mode in ["open", "feedback", "random"]:
                now, _, s = local.paired_reset(env, task, seed)
                if not np.array_equal(st, s) or sha(now) != sha(obs):
                    raise ValueError("unpaired")
                rng = np.random.default_rng(seed + 777)
                series = []
                chosen = []
                next_at = 0
                for t in range(100):
                    if t >= next_at:
                        z = eye(now)
                        span = 48 if mode == "open" else 24
                        if mode == "feedback" and np.linalg.norm(z - g) < 8:
                            span = 8
                        j = (
                            select(g - z, means, spread, span)
                            if mode != "random"
                            else int(rng.integers(len(bank)))
                        )
                        chosen.append(
                            dict(
                                t=t,
                                index=j,
                                predicted=means[j, span // 8 - 1].tolist(),
                                delta=(g - z).tolist(),
                            )
                        )
                        start = t
                        next_at = t + span if mode != "open" else 100
                    now, _, term, trunc, info = env.step(bank[j, t - start])
                    xy = np.asarray(info["xy"])
                    series.append(
                        dict(
                            distance=float(np.linalg.norm(xy - center)),
                            entered=bool(env.unwrapped.xy_to_ij(xy) in nxt),
                        )
                    )
                    if term or trunc:
                        break
                data[mode] = dict(
                    choices=chosen,
                    metrics=series,
                    crossed=any(x["entered"] for x in series),
                    center=min(x["distance"] for x in series) <= float(env.unwrapped._goal_tol),
                )
            rows.append(dict(task=task, seed=seed, images=sha(obs) + sha(goal), runs=data))
            save_json(a.out / "dev.json", rows)
            if len(rows) % 4 == 0:
                print(
                    "dev",
                    len(rows),
                    {k: [sum(x["runs"][k][m] for x in rows) for m in ("crossed", "center")] for k in data},
                    flush=True,
                )


def run(a):
    import ogbench

    a.out.mkdir(exist_ok=True, parents=True)
    replay = np.load(a.train / "rgb5.npy", "r")
    features = get_encoder(replay[::5301].copy())
    bank = actions(a.seed, a.size, 100)
    spec = dict(
        source=file_digest(Path(__file__)),
        env=local.ENV_NAME,
        encoder=features,
        bank_hash=hashlib.sha256(bank.tobytes()).hexdigest(),
        seed=a.seed,
        size=a.size,
        reps=a.reps,
        extra_steps=48 * a.size * a.reps,
    )
    cfg = a.out / "plan.json"
    if cfg.exists() and json.loads(cfg.read_text()) != spec:
        raise ValueError("Changed plan")
    save_json(cfg, spec)
    print(spec, flush=True)
    eye = Vision(features)
    env = ogbench.make_env_and_datasets(local.ENV_NAME, env_only=True)
    try:
        rows = collect(env, a, eye, bank)
        means, spread = fit(rows)
        print("extent", np.ptp(means[:, -1], 0), "instability", np.median(spread[:, -1]), flush=True)
        evaluate(env, a, eye, bank, means, spread)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/multimodal/omni_v12/ant/rhythm_dev"))
    p.add_argument("--train", type=Path, default=Path("/root/jepa-lab/data/hjepa/ant_train"))
    p.add_argument("--size", type=int, default=80)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, default=81987)
    run(p.parse_args())
