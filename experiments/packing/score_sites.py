"""Extract actual scoring sites independently of OGBench's settled observation.

The planner never sees this file. Store physical coordinates in thirds of
one millimeter, enough to represent the grids in all three environments.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from functools import lru_cache

import numpy as np

from . import analysis, cameras, chunk_study, reference
from . import protocol as p

SIZES = (8, 12, 16)
UNIT = 3000


def path(n):
    return reference.DIR / f"targets{n}.json"


@lru_cache
def fixture(n):
    env = cameras.camera_env(n)
    p.reset(env, n, 42, 1)
    return env


def extract(job):
    n, g, t = job
    env = fixture(n)
    b = env.unwrapped
    rows = []
    for i in range(10):
        seed = p.seed_for(g, t, i, chunk_study.SPLIT)
        initial, goal = p.reset(env, n, seed, t)
        site = b._data.mocap_pos[b._cube_target_mocap_ids].copy()
        ints = np.rint(site * UNIT).astype(int)
        np.testing.assert_allclose(site, ints / UNIT, rtol=0, atol=1e-12)
        objects = np.stack([b._data.joint(f"object_joint_{j}").qpos[:3] for j in range(n)])
        np.testing.assert_array_equal(
            b._compute_successes(), np.linalg.norm(objects - site, axis=1) <= 0.04
        )
        delta = 1000 * np.linalg.norm(site - (goal * 0.1 + [0.425, 0, 0]), axis=1)
        rows.append(
            [seed, p.key(initial, goal), ints.ravel().tolist(), round(float(delta.max()), 6)]
        )
    return rows


@lru_cache
def sites(n):
    d = json.loads(path(n).read_text())
    p.check(
        d["cubes"] == n
        and d["units_per_metre"] == UNIT
        and d["source"] == p.digest(__file__)
        and d["split"] == chunk_study.SPLIT
        and d["revision"] == p.REV,
        "Target record",
    )
    result = {}
    for seed, start, xyz, _ in d["rows"]:
        result[seed, start] = np.array(xyz).reshape(n, 3) / UNIT
    p.check(len(result) == len(d["rows"]) == 400, "Target keys")
    return result


def run(n, workers, write):
    jobs = [(n, g, t) for t in range(1, 6) for g in p.GROUPS]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        rows = sum(pool.map(extract, jobs), [])
    info = dict(
        source=p.digest(__file__),
        revision=p.REV,
        cubes=n,
        split=chunk_study.SPLIT,
        units_per_metre=UNIT,
        columns=["reset", "initial_and_goal_sha256", "score_xyz", "largest_settling_offset_mm"],
        rows=rows,
    )
    analysis.save(
        path(n), json.dumps(info, separators=(",", ":")).replace("],[", "],\n[") + "\n", write
    )
    print(n, len(sites(n)), max(r[-1] for r in rows), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("sizes", nargs="+", type=int, choices=SIZES)
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--write", action="store_true")
    a = q.parse_args()
    for n in a.sizes:
        run(n, a.workers, a.write)
