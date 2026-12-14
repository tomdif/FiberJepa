"""Generate varied contact experience from procedural, joined rectangles.

Only camera frames and sent commands are used for fitting. Geometry and the
motor path are sampled before control begins. The simulator has no goals from
any evaluation set, no actor, no success filter and no access to checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from dataclasses import astuple, dataclass
from pathlib import Path
from types import MethodType

import numpy as np

from .transcript import ROOT, check
from .transfer import PUSH, pool, setup

CACHE = Path("scratch/silhouettes")
DEST = ROOT / "silhouettes-training"
GROUPS = 128
SIZE = 512
STEPS = 25
SEED = 713655498
PROBE = 512179469


@dataclass(frozen=True)
class Body:
    width: float
    height: float
    stem_width: float
    stem_length: float
    offset: float
    scale: float
    inertia: float

    @property
    def center(self):
        """Average of the two geometric centers for equal part masses."""
        return self.scale * np.array((self.offset / 2, (3 * self.height + self.stem_length) / 4))

    @property
    def vertices(self):
        a = self.width / 2
        b = self.stem_width / 2
        x = self.offset
        t = self.height
        h = t + self.stem_length
        points = np.array(
            [
                ((-a, t), (a, t), (a, 0), (-a, 0)),
                ((x - b, t), (x - b, h), (x + b, h), (x + b, t)),
            ]
        )
        return points * self.scale

    def add(self, env, position, angle, color, **unused):
        """Construct an instance in a private training world."""
        import pygame
        import pymunk

        body = pymunk.Body(1.0, self.inertia * self.scale**2)
        pieces = [pymunk.Poly(body, v.tolist()) for v in self.vertices]
        for p in pieces:
            p.color = pygame.Color(color)
        body.center_of_gravity = tuple(self.center)
        body.position = position
        body.angle = angle
        env.space.add(body, *pieces)
        return body


def draw(rng):
    """Continuously sampled lengths, widths, attachment points and inertia."""
    # One arm may meet the bar anywhere along it. Include precisely centered
    # and flush joints as well as the intervening range and its reflection.
    while True:
        unit = rng.uniform(18, 34)
        width = rng.uniform(1.7, 4.2)
        height = rng.uniform(0.8, 1.2)
        stem_width = rng.uniform(0.8, 1.2)
        length = rng.uniform(0.7, 3.4)
        z = rng.uniform(-1.0, 1.0)
        mode = rng.integers(4)
        if mode == 0:
            z = 0.0
        elif mode == 1:
            z = float(np.sign(z))
        offset = z * (width - stem_width) / 2
        inertia = rng.uniform(2.85, 4.05)
        result = Body(width, height, stem_width, length, offset, unit, inertia)
        radius = np.linalg.norm(result.vertices - result.center, axis=-1).max()
        if 30 <= radius <= 94:
            return result, radius


def basis(x):
    return np.stack((np.cos(x), np.sin(x)), axis=-1)


def requests(rng, start, center, radius):
    """An open-loop sweep with varying approach distance, direction and curvature."""
    t = np.arange(STEPS + 1)
    intent = rng.uniform(-np.pi, np.pi)
    total = rng.choice([-1, 1]) * rng.uniform(0.1, 2.2) * np.pi
    frac = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    theta = intent + total * frac + rng.normal(0, 0.38, 5)
    radii = rng.uniform(0.12, 1.26, 5) * radius
    radii[0] *= 0.72
    radii[-1] = rng.uniform(24, 158)
    anchors = center + basis(theta) * radii[:, None]
    xp = np.r_[0, np.arange(5, 26, 5)]
    points = np.vstack((start, anchors))
    points = np.stack([np.interp(t, xp, x) for x in points.T], -1)
    # Apply a smooth perturbation followed by bounded motor noise.
    drift = rng.uniform(-15, 15, (2, 2))
    points += np.sin((t[:, None] / STEPS) * np.array([1.0, 3.0]) * np.pi) @ drift
    change = np.diff(points, axis=0) / 40.7
    change += rng.normal(0, rng.uniform(0, 0.08), change.shape)
    return np.clip(change, -1, 1).astype(np.float32)


def example(rng):
    obj, radius = draw(rng)
    theta = rng.uniform(0, 2 * np.pi)
    center = rng.uniform(174.0, 338.0, 2)
    pusher = center + rng.uniform(radius + 23, radius + 76) * basis(rng.uniform(-np.pi, np.pi))
    dx, dy = obj.center
    origin = center - dx * basis(theta) - dy * basis(theta + np.pi / 2)
    initial = np.r_[pusher, origin, theta, 0.0, 0.0]
    moves = requests(rng, pusher, center, radius)
    return obj, initial, moves, int(rng.integers(1, 2**31))


def batch(j, n=SIZE, probe=False):
    check(0 <= j < GROUPS and n > 0, "Batch")
    rng = np.random.default_rng([PROBE if probe else SEED, j])
    raw = [example(rng) for _ in range(n)]
    return dict(
        parameters=np.array([astuple(r[0]) for r in raw], dtype="<f8"),
        initial=np.stack([r[1] for r in raw]).astype("<f8"),
        commands=np.stack([r[2] for r in raw]).astype("<f4"),
        seeds=np.array([r[3] for r in raw], dtype="<i8"),
    )


def reset(env, shape, initial, seed):
    obj = Body(*shape)
    env.add_tee = MethodType(obj.add, env)
    env.reset(
        seed=int(seed),
        options=dict(
            state=initial.copy(), goal_state=initial.copy(), variation_values={"block.shape": 2}
        ),
    )
    check(np.allclose(env._get_obs(), initial, rtol=0, atol=1e-8), "Unstable reset")
    check(np.allclose(env.block.center_of_gravity, obj.center, rtol=0, atol=1e-8), "Center")
    check(abs(env.block.moment - obj.inertia * obj.scale**2) < 1e-5, "Moment")


def render(env, data):
    import cv2

    n = len(data["initial"])
    frames = np.empty((n, STEPS + 1, 112, 112, 3), np.uint8)
    active = np.zeros(n, np.int16)

    def image():
        frame = env.render()
        check(frame.dtype == np.uint8 and frame.shape == (224, 224, 3), "Camera format")
        return cv2.resize(frame, (112, 112), interpolation=cv2.INTER_AREA)

    for i in range(n):
        reset(env, data["parameters"][i], data["initial"][i], data["seeds"][i])
        frames[i, 0] = image()
        for t, u in enumerate(data["commands"][i], 1):
            _, _, _, stop, info = env.step(u.astype(float))
            check(not stop, "Truncated")
            frames[i, t] = image()
            active[i] += int(info["n_contacts"] > 0)
    return frames, active


def path(j):
    return DEST / f"batch_{j:03d}.npz"


def images(j):
    return CACHE / f"rgb_{j:03d}.npy"


def pixel_hash(frames):
    return np.stack([np.frombuffer(hashlib.sha256(x).digest(), np.uint8) for x in frames])


def run(groups, smoke, save_rgb):
    from .loop_sources import store

    setup()
    with pool(PUSH, 1) as envs:
        for j in groups:
            begin = time.monotonic()
            data = batch(j, n=16 if smoke else SIZE, probe=smoke)
            frames, active = render(envs[0], data)
            hashes = pixel_hash(frames)
            if smoke:
                second, count = render(envs[0], data)
                check(np.array_equal(second, frames) and np.array_equal(count, active), "Repeat")
            else:
                store(path(j), dict(**data, active=active, hashes=hashes))
                if save_rgb:
                    CACHE.mkdir(parents=True, exist_ok=True)
                    p = images(j)
                    if p.exists():
                        check(
                            np.array_equal(np.load(p, mmap_mode="r", allow_pickle=False), frames),
                            "Cached images",
                        )
                    else:
                        temp = p.with_suffix(".tmp")
                        with temp.open("xb") as f:
                            np.save(f, frames, allow_pickle=False)
                        temp.rename(p)
            print(
                "batch",
                j,
                "count",
                len(active),
                "any contact",
                int((active > 0).sum()),
                "active",
                int(active.sum()),
                "seconds",
                round(time.monotonic() - begin, 2),
                flush=True,
            )
            del frames


def validate(j):
    with np.load(path(j), allow_pickle=False) as f:
        raw = dict(f)
    reference = batch(j)
    check(set(raw) == set(reference) | {"active", "hashes"}, "Columns")
    for k, expected in reference.items():
        check(
            raw[k].dtype == expected.dtype and np.array_equal(raw[k], expected), "Sampling changed"
        )
    check(
        raw["active"].shape == (SIZE,) and np.all((raw["active"] >= 0) & (raw["active"] <= STEPS)),
        "Counts",
    )
    check(raw["hashes"].shape == (SIZE, 32) and raw["hashes"].dtype == np.uint8, "Image signatures")
    return raw


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", choices=range(GROUPS), type=int, default=range(GROUPS))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--save-rgb", action="store_true")
    run(**vars(p.parse_args()))
