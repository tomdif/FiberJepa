"""Extra simulation training data for velocity-conditioned contact control.

Only default T silhouettes are used. The generator randomizes the training
physics, reset and open-loop commands. Learning sees image moments and
actions, never the sampled physical parameters, state, reward or goal.
"""

import argparse
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_contact_impulse import appearance, pack
from .omni_v12_cycle import ROOT, read

DATA = ROOT / "contact" / "train_impact"


def measure(im, features):
    p = pack(im)
    a, o = features
    y, x = np.nonzero(p == a[1])
    r, c = np.nonzero(p == o[1])
    if len(x) < 12 or len(r) < 120:
        return None
    agent = x.mean() + 1j * y.mean()
    center = c.mean() + 1j * r.mean()
    v = c + 1j * r - center
    v /= max(1.0, np.mean(np.abs(v) ** 2) ** 0.5)
    signals = [agent, center, (v * abs(v) ** 2).mean(), (v**2).mean(), (v**3).mean(), (v**4).mean()]
    return np.array([[s.real, s.imag] for s in signals], np.float32).reshape(-1)


def generate(env, rng, seed):
    env.reset(seed=seed)
    u = env.unwrapped
    # Environment and data-collection setup only. The T keeps its original
    # shape, with no use of the plus, L, target physics or obstacles.
    mass = rng.choice([1.0, 1.8, 2.7, 4.4, 5.6])
    u.block.mass = float(mass)
    u.block.moment = float(mass * rng.uniform(2200, 4300))
    u.space.damping = float(rng.uniform(0.34, 0.98))
    mu = float(rng.choice([0.02, 0.13, 0.36, 0.67, 0.95]))
    for shape in u.block.shapes:
        shape.friction = mu
    b = rng.uniform(136.0, 376.0, 2)
    a = rng.uniform(-np.pi, np.pi)
    direction = np.array([np.cos(a), np.sin(a)])
    radius = rng.uniform(49.0, 71.0)
    u._set_state(np.r_[b - radius * direction, b, rng.uniform(-np.pi, np.pi), 0.0, 0.0])
    # Plan a broad family of approach, push and release controls.
    count = rng.integers(4, 14)
    turn = rng.normal(0, 0.25)
    speed = rng.uniform(0.46, 1.05)
    ramp = rng.uniform(-0.50, 0.24)
    coast = rng.uniform(0, 0.55)
    basis = np.stack([direction, [-direction[1], direction[0]]])
    commands = []
    for k in range(20):
        if k < count:
            v = np.array([speed + ramp * k / count, turn * rng.uniform(0.2, 1)]) + rng.normal(0, 0.14, 2)
        else:
            v = coast * rng.normal(0, 0.6, 2)
        commands.append((v @ basis).clip(-1.0, 1.0))
    images = [env.render().copy()]
    for command in commands:
        env.step(command)
        images.append(env.render().copy())
    features = appearance(images[0], images[-1])
    if features is None:
        return None
    poses = [measure(im, features) for im in images]
    if any(q is None for q in poses):
        return None
    poses = np.stack(poses)
    if np.linalg.norm(poses[-1, 2:4] - poses[0, 2:4]) < 8:
        return None
    return poses, np.float32(commands)


def run(a):
    import cv2

    from fiber.evaluate import close_env, make_env

    cv2.setNumThreads(1)
    DATA.mkdir(exist_ok=True, parents=True)
    config = dict(
        script=file_digest(Path(__file__)),
        worker=a.worker,
        n=a.n,
        steps=a.n * 20,
        seed=1531200 + a.worker * 3000,
    )
    file = DATA / f"part_{a.worker}.npz"
    receipt = file.with_suffix(".json")
    if receipt.exists():
        assert read(receipt)["spec"] == config and read(receipt)["sha"] == file_digest(file)
        return
    rng = np.random.default_rng(config["seed"])
    env = make_env("pusht")
    rows = []
    try:
        for j in range(a.n):
            q = generate(env, rng, config["seed"] + j)
            if q is not None:
                rows.append(q)
            if j % 250 == 0:
                print(a.worker, j, len(rows), flush=True)
    finally:
        close_env(env)
    states, actions = zip(*rows, strict=True)
    np.savez(file, poses=np.stack(states), actions=np.stack(actions))
    save_json(receipt, dict(spec=config, kept=len(rows), sha=file_digest(file)))
    print("kept", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, required=True)
    p.add_argument("--n", type=int, default=2000)
    run(p.parse_args())
