"""Procedural scaling stress test. Every reset gets a new permutation and goal geometry."""

from __future__ import annotations

from importlib import metadata

import numpy as np

from . import protocol as p

SIZES = (16, 24, 32)
FAMILIES = ("permutation", "scatter", "pairs", "towers")
LIMIT = {16: 3000, 24: 4500, 32: 6000}
SALT = {"development": 41829351, "reserve": 72225190, "repeat": 53008691}
QUIET = 25
HOLD = 10


def lattice():
    # The 8 cm spacing leaves more than one diagonal between centers even
    # after the two independent 1 cm per-axis jitters during CubeEnv.reset.
    return np.stack(
        np.meshgrid(np.linspace(0.305, 0.545, 4), np.linspace(-0.28, 0.28, 8)), -1
    ).reshape(-1, 2)


def sample_xy(count, generator):
    # Farthest point sampling without reference to the observed state.
    # Redraw only the geometry if the site separation requirement fails.
    for _ in range(100):
        pool = generator.uniform((0.285, -0.31), (0.565, 0.31), size=(1024, 2))
        chosen = [0]
        d = np.full(len(pool), np.inf)
        while len(chosen) < count:
            dv = pool - pool[chosen[-1]]
            d = np.minimum(d, np.einsum("ij,ij->i", dv, dv))
            i = int(d.argmax())
            if d[i] < 0.064**2:
                break
            chosen.append(i)
        if len(chosen) == count:
            return pool[chosen]
    raise ValueError("Could not generate well-separated target sites")


def layout(n, family, index, split):
    p.check(n in SIZES and family in FAMILIES and 0 <= index < 100, "Bad scenario")
    s = np.random.SeedSequence([SALT[split], n, FAMILIES.index(family), index])
    choice, episode = s.spawn(2)
    r = np.random.default_rng(choice)
    cells = r.permutation(lattice())[:n]
    initial = np.column_stack((cells, np.full(n, 0.02)))
    height = {"permutation": 1, "scatter": 1, "pairs": 2, "towers": 4}[family]
    sites = cells if family == "permutation" else sample_xy(n // height, r)
    target = np.column_stack(
        [np.repeat(sites, height, axis=0), 0.02 + 0.04 * np.tile(np.arange(height), len(sites))]
    )
    # No object starts close to its target, including upper levels projected
    # onto the table. The goal of an object is not identified by its color.
    for _ in range(10000):
        perm = r.permutation(n)
        if (np.linalg.norm(initial[:, :2] - target[perm, :2], axis=1) > 0.064).all():
            break
    else:
        raise ValueError("Unable to draw a derangement")
    return dict(task_name=family, init_xyzs=initial, goal_xyzs=target[perm]), int(
        episode.generate_state(1)[0]
    )


def make(n):
    """New task set and object count on stock CubeEnv. Keep physics unchanged."""
    from ogbench.manipspace.envs.cube_env import CubeEnv

    for k, v in p.VERSIONS.items():
        p.check(metadata.version(k) == v, "Dependency drift in " + k)
    p.check(n in SIZES, "Wrong object count")

    class ScalingEnv(CubeEnv):
        def set_tasks(self):
            self._num_cubes = n
            self.task_infos = [layout(n, FAMILIES[0], 0, "development")[0]]

    env = ScalingEnv(env_type="octuple", use_oracle_rep=True, terminate_at_goal=False)
    env._cube_colors = np.tile(env._cube_colors, ((n + 7) // 8, 1))[:n]
    env._cube_success_colors = np.tile(env._cube_success_colors, ((n + 7) // 8, 1))[:n]
    return env


def start(env, n, family, index, split):
    case, seed = layout(n, family, index, split)
    env.task_infos[0] = case
    x, g = p.reset(env, n, seed, 1)
    # Read exact scoring targets for grading only, never as policy input.
    scoring = env._data.mocap_pos[env._cube_target_mocap_ids].copy()
    p.check(scoring.shape == (n, 3), "Target table")
    p.check(
        np.linalg.norm(p.positions(x) * 0.1 + [0.425, 0.0, 0.0] - scoring, axis=-1).min() > 0.04,
        "Initially matched",
    )
    return x, g, scoring, seed
