"""New instances with a feasible 75-move witness, sampled without a planner.

The simulator produces all goals before policy evaluation. Only role-free
RGB images and a zero action history initialize the tested controller.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .arrangements import gap, reset, unit, witness
from .transcript import DOCS, check, emit, sha
from .transfer import GOAL, PUSH

FOLDER = DOCS / "turn_return"
CACHE = Path("scratch/turn-return")
GROUPS = ("translate", "turn", "translate_return", "turn_return")
PANELS = {"practice": (62102763, 64), "independent": (89760116, 256)}
RULES = ("probe", "practice", "independent")
BUDGET = 90
BATCH = 16


def move(rng, kind):
    """Approach, sweep around an off-center point, then leave or return."""
    check(kind in GROUPS, "Unknown motion")
    p = rng.uniform(207, 305, 2)
    heading, phi = rng.uniform(0, 2 * np.pi, 2)
    actor = p + rng.uniform(150, 181) * unit(phi)
    shift = kind.startswith("translate")
    sign = rng.choice([-1, 1])
    offset = sign * rng.uniform(0, 55)
    center = p + offset * unit(phi + np.pi / 2)
    radius = rng.uniform(70, 116)
    sweep = sign * rng.uniform(0.4, 1.8) if shift else sign * rng.uniform(2.2, 5.8)
    finish = rng.uniform(-151, -85) if shift else rng.uniform(39, 104)
    t = np.linspace(0, 1, 46)
    s = t * t * (3 - 2 * t)
    radius_t = (1 - s) * radius + s * finish
    angle = phi + s * sweep
    arc = center + radius_t[:, None] * np.stack((np.cos(angle), np.sin(angle)), 1)
    last = (
        actor
        if kind.endswith("return")
        else p + rng.uniform(76, 181) * unit(phi + rng.uniform(1, 5.28))
    )
    points = np.concatenate(
        [np.linspace(actor, arc[0], 13)[:-1], arc[:-1], np.linspace(arc[-1], last, 19)]
    )
    if points.min() < 24 or points.max() > 488:
        return None
    delta = (np.diff(points, axis=0) / 40.7).astype(np.float32)
    check(delta.shape == (GOAL, 2), "Command count")
    if np.abs(delta).max() > 1:
        return None
    return np.r_[actor, p, heading, 0.0, 0.0], delta


def accept(kind, s, g):
    finger, shift, turn = gap(s, g)
    if not (
        25 <= g[:2].min() and g[:2].max() <= 487 and 114 <= g[2:4].min() and g[2:4].max() <= 398
    ):
        return False
    effect = (shift >= 100 and turn <= 60) if kind.startswith("translate") else turn >= 120
    task = finger <= 15 if kind.endswith("return") else finger >= 140
    return bool(effect and task)


def example(env, rng, group):
    proposed = move(rng, group)
    if proposed is None:
        return
    state, u = proposed
    seed = int(rng.integers(1, 2**31))
    reset(env, seed, state, state)
    if env.n_contact_points:
        return
    contact = 0
    for a in u:
        obs, _, _, truncated, info = env.step(a.astype(float))
        check(not truncated, "Witness time limit")
        contact += int(info["n_contacts"] > 0)
    goal = obs["state"]
    if not contact or not accept(group, state, goal):
        return
    first, last, hit = witness(env, seed, state, u, goal)
    if hit <= 25:
        return
    row = dict(
        kind=group,
        seed=seed,
        initial=state.tolist(),
        goal=goal.tolist(),
        path=u.tolist(),
        reached=hit,
        contact=contact,
        frames=[sha(v.tobytes()) for v in (first, last)],
    )
    return row, np.stack([first, last])


def generate(env, seed, target):
    output = []
    for j, group in enumerate(GROUPS):
        rng = np.random.default_rng([seed, j])
        count = 0
        for i in range(1500 * target):
            pair = example(env, rng, group)
            if pair is None:
                continue
            output.append(pair)
            count += 1
            if count == target:
                break
        print(group, count, "from", i + 1, flush=True)
        check(count == target, "Insufficient qualifying witnesses")
    return output


def validate(rows, n):
    check(len(rows) == n * len(GROUPS), "Panel size")
    frames = set()
    for i, row in enumerate(rows):
        group = row["kind"]
        check(group == GROUPS[i // n], "Stratum")
        s, g, u = (np.asarray(row[k]) for k in ("initial", "goal", "path"))
        check(
            s.shape == g.shape == (7,) and np.isfinite(s + g).all() and accept(group, s, g),
            "Endpoint",
        )
        check(
            u.shape == (GOAL, 2)
            and np.abs(u).max() <= 1
            and np.array_equal(u, u.astype(np.float32)),
            "Witness",
        )
        check(25 < row["reached"] <= GOAL and 0 < row["contact"] <= GOAL, "Witness events")
        for f in row["frames"]:
            check(len(f) == 64 and f not in frames, "Repeated frame")
            frames.add(f)
    return frames


def file(panel):
    return FOLDER / (panel + ".jsonl")


def read_cases(panel):
    text = file(panel).read_text()
    rows = [json.loads(line) for line in text.splitlines()]
    frames = validate(rows, PANELS[panel][1])
    if panel == "independent":
        data, _ = read_cases("practice")
        check(frames.isdisjoint(f for row in data for f in row["frames"]), "Practice reuse")
    return rows, sha(text.encode())


class Arcs:
    task = "pusht"
    panel = PUSH
    act = np.zeros((0, 2), np.float32)

    def __init__(self, panel):
        self.source, self.digest = read_cases(panel)
        with np.load(CACHE / (panel + ".npz"), allow_pickle=False) as f:
            self.frames_rgb = f["rgb"]
        n = len(self.source)
        check(
            self.frames_rgb.shape == (n, 2, 224, 224, 3) and self.frames_rgb.dtype == np.uint8,
            "RGB",
        )
        for r, x in zip(self.source, self.frames_rgb, strict=True):
            check(r["frames"] == [sha(v.tobytes()) for v in x], "RGB digest")
        self.rows = np.arange(n) * (GOAL + 1)
        self.arr = dict(row=self.rows, episode=np.arange(n), start=np.zeros(n, int))
        self.episodes = SimpleNamespace(
            ep=np.repeat(np.arange(n), GOAL + 1), st=np.tile(np.arange(GOAL + 1), n)
        )

    def frames(self, rows):
        i, t = np.divmod(rows, GOAL + 1)
        check(np.isin(t, [0, GOAL]).all(), "Only endpoint observations")
        return self.frames_rgb[i, t // GOAL].copy()

    def configure(self, env, row, d, seed):
        i, t = divmod(row, GOAL + 1)
        check(t == 0 and d == GOAL, "Window")
        c = self.source[i]
        reset(env, c["seed"], np.asarray(c["initial"]), np.asarray(c["goal"]))
        check(np.array_equal(env.render(), self.frames_rgb[i, 0]), "Reset")


def main(panel, write, offline):
    if offline:
        check(not write and panel != "probe", "Require existing panel")
        rows, sig = read_cases(panel)
        print(panel, len(rows), sig)
        return
    from fiber.evaluate import close_env, make_env

    sim = make_env("pusht")
    probe = panel == "probe"
    try:
        entries = generate(sim, *((9938012, 12) if probe else PANELS[panel]))
    finally:
        close_env(sim)
    rows, frames = zip(*entries, strict=True)
    validate(rows, 12 if probe else PANELS[panel][1])
    if probe:
        return
    text = "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
    FOLDER.mkdir(parents=True, exist_ok=True)
    emit(file(panel), text, write and not file(panel).exists())
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / (panel + ".npz")
    if not cache.exists():
        with cache.open("xb") as f:
            np.savez_compressed(f, rgb=np.stack(frames))
    db = Arcs(panel)
    print(panel, len(db.rows), db.digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=RULES)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--offline", action="store_true")
    main(**vars(parser.parse_args()))
