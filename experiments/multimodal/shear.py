"""A camera-free, synthetic force experiment with matched command integrals.

A compliant pad moves horizontally and vertically over a cart on a rail.
Its normal spring and friction coefficient are hidden. Each pair starts
with the same two measurement intervals. Both future programs visit the
same command multiset and finish with the same command. Only order varies.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .download import digest
from .robot_data import HISTORY, WINDOW, ensure, store, valid_rows

DT = 0.04  # seconds per sensor sample
STEPS = 8  # integration substeps per sample
MASS = 0.5  # kilograms
DRAG = 0.6  # newton seconds per meter
SPEED = 0.45  # m/s at full horizontal command
DEPTH = 0.06  # m/s at full vertical command
COUNT = {"train": 49152, "dev": 2048, "test": 4096, "new_surface": 4096}
SEED = 817492


def sample(rng, n, high_grip=False):
    """SI quantities, common initial conditions, independently varied surfaces."""
    mu = rng.uniform(*((0.85, 1.1) if high_grip else (0.08, 0.75)), size=n)
    k = rng.uniform(550.0, 1550.0, size=n)
    pos = rng.uniform(-0.025, 0.025, n)
    depth = rng.uniform(0.0005, 0.004, n)
    history = rng.uniform([-1, -0.3], [1, 0.3], size=(n, HISTORY, 2))
    history[:, 0, 0] = rng.choice([-1, 1], size=n) * rng.uniform(0.55, 1, size=n)
    plan = rng.integers(-16, 17, size=(n, WINDOW, 2)) / 16.0
    perms = rng.random((n, WINDOW - 1)).argsort(1)
    alt = np.concatenate([plan[np.arange(n)[:, None], perms], plan[:, -1:]], axis=1)
    equal = (plan == alt).all((1, 2))
    alt[equal, :-1] = np.roll(plan[equal, :-1], 1, axis=1)
    both = np.stack((plan, alt), 1)
    # Include a zero placeholder on the final sample, never used for prediction.
    moves = np.concatenate(
        [np.repeat(history[:, None], 2, axis=1), both, np.zeros((n, 2, 1, 2))], 2
    )
    return (*[a.repeat(2) for a in (mu, k, pos, depth)], moves.reshape(n * 2, -1, 2))


def integrate(mu, k, x, depth, moves):
    """Backward Euler drag, then the impulse that sticks or saturates at Coulomb slip."""
    h = DT / STEPS
    x = x.copy()
    depth = depth.copy()
    v = np.zeros_like(x)
    q = np.zeros_like(x)
    normal = k * np.maximum(depth, 0)
    shear = np.zeros_like(x)
    state = []
    touch = []
    for u in moves.transpose(1, 0, 2):
        state.append(np.stack([x, depth, q], axis=1))
        touch.append(np.stack([normal, shear], axis=1))
        speed = SPEED * u[:, 0]
        for _ in range(STEPS):
            x += h * speed
            depth += h * DEPTH * u[:, 1]
            normal = k * np.maximum(depth, 0)
            bound = mu * normal
            free = v / (1 + h * DRAG / MASS)
            shear = np.clip((speed - free) * MASS / h, -bound, bound)
            v = free + h * shear / MASS
            q += h * v
    return np.stack(state, 1), np.stack(touch, 1)


def generate(n, seed, high_grip=False):
    rng = np.random.default_rng(seed)
    values = sample(rng, n, high_grip)
    mu, _, _, _, u = values
    state, force = integrate(*values)
    ensure((np.abs(force[:, :, 1]) <= mu[:, None] * force[:, :, 0] + 1e-10).all(), "Friction cone")
    for observation in (state, force):
        ensure(
            np.array_equal(observation[::2, : HISTORY + 1], observation[1::2, : HISTORY + 1]),
            "Context",
        )
    a, b = u[::2, HISTORY:-1], u[1::2, HISTORY:-1]
    ensure(
        np.all((a != b).any((1, 2)))
        and np.array_equal(a.sum(1), b.sum(1))
        and np.array_equal(a[:, -1], b[:, -1]),
        "Intervention",
    )
    ensure(
        np.allclose(state[::2, -1, :2], state[1::2, -1, :2], rtol=0, atol=1e-12), "Motor endpoint"
    )
    t = u.shape[1]
    result = dict(
        episode=np.arange(2 * n, dtype=np.int32).repeat(t),
        step=np.tile(np.arange(t, dtype=np.int32), 2 * n),
    )
    for key, arr in (("state", state), ("touch", force), ("action", u)):
        result[key] = arr.astype(np.float32).reshape(-1, arr.shape[-1])
    rows = valid_rows(result["episode"], result["step"])
    ensure(len(rows) == 2 * n and (result["step"][rows] == HISTORY).all(), "Unpaired windows")
    return result


def build(out):
    index = {}
    for i, (split, n) in enumerate(COUNT.items()):
        path = out / "shear" / (split + ".npz")
        arrays = generate(n, SEED + i, split == "new_surface")
        store(path, **arrays)
        index[split] = dict(
            seed=SEED + i, pairs=n, windows=n * 2, frames=len(arrays["step"]), sha256=digest(path)
        )
        print(split, n, "pairs", flush=True)
    (out / "shear" / "index.json").write_text(json.dumps(index, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("scratch/joint"))
    build(**vars(parser.parse_args()))
