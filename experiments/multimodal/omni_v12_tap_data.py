"""RGB-only active contact data for the unfamiliar PushT simulator.
Learn the impulse response of one short strike and withdrawal, including
latent angular motion over several frames. No expert or rewards are read.
This is extra deployment interaction and must be reported separately.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read
from .omni_v12_fixed_snapshot import hash_arrays
from .omni_v12_inertia_data import CACHE, OUT
from .omni_v12_inertia_views import View
from .omni_v12_skim import fit
from .omni_v12_stage import angle, rotate, supports, unit

ROOT = OUT / "tap"
DATA = CACHE / "tap"
N = 1280
PARTS = 2
BASE = 49730000


def aim(grid, p):
    q, n = supports(grid)
    i = np.argmin(abs(angle(p, q)))
    return q[i]


def servo(displacement, last, rot):
    # Invert the two-command free response estimated from action history.
    u = (displacement - 4.87 * last) / 12.94
    cmd = u @ rot.T
    return (cmd / max(1.0, abs(cmd).max())).astype(np.float32)


def tap(axis, force, rot):
    # One approach, one pullback, then let the body move freely.
    u = force @ rot.T
    u = u / max(1.0, abs(u).max())
    back = (-0.48 * (u @ rot) + axis * 0.13) @ rot.T
    return np.stack([u, back, np.zeros(2), np.zeros(2)]).astype(np.float32)


def probe(env, seed, rot):
    rng = np.random.default_rng(876234 + seed)
    x, g, _ = env.reset_task(seed=seed)
    v = View(x, g)
    if not v.ok:
        return None, 0
    z = v.previous
    pos = z[:2] - z[2:4]
    offset = aim(v.template, pos)
    pad = offset + unit(offset) * rng.uniform(1.2, 3.8)
    last = np.zeros(2)
    imgs = [x.copy()]
    actions = []
    for j in range(3):
        rel = z[:2] - z[2:4]
        c = servo(pad - rel, last, rot)
        last = c @ rot
        x, _, _ = env.step_policy_action(c)
        actions.append(c.copy())
        imgs.append(x.copy())
        z = v.sense(x)
        if z is None:
            return None, len(actions)
    axis = unit(z[:2] - z[2:4])
    force = rotate(-axis, rng.uniform(-0.66, 0.66)) * rng.uniform(0.23, 1.19)
    for u in tap(axis, force, rot):
        x, _, _ = env.step_policy_action(u)
        actions.append(u.copy())
        imgs.append(x.copy())
    return dict(images=np.stack(imgs), goal=g.copy(), actions=np.stack(actions)), len(actions)


def gather(j, part):
    from . import omni_v10_pusht_screened_contact_test as screen

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    (rot, rho), info = fit(j)
    assert rho > 0.77
    DATA.mkdir(parents=True, exist_ok=True)
    root = ROOT / f"data/c{j}_{part}"
    root.mkdir(parents=True, exist_ok=True)
    name, factory = screen.make_five_contact_worlds()[j]
    env = factory()
    seeds = [BASE + j * 10000 + i for i in range(part, N, PARTS)]
    spec = dict(
        source=file_digest(Path(__file__)),
        calibration=info,
        world=name,
        part=part,
        seeds=seeds,
        sim=file_digest(Path(screen.__file__)),
        steps=7,
    )
    path = root / "run.json"
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    try:
        for block in range(0, len(seeds), 32):
            f = DATA / f"c{j}_{part}_{block}.npz"
            record = root / f"{block}.json"
            if record.exists():
                assert read(record)["sha"] == file_digest(f)
                continue
            rows = []
            counts = []
            ids = []
            for s in seeds[block : block + 32]:
                v, t = probe(env, s, rot)
                counts.append(t)
                if v is not None:
                    rows.append(v)
                    ids.append(s)
            batch = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
            with f.with_suffix(".partial").open("wb") as out:
                np.savez_compressed(out, seeds=np.array(ids), **batch)
            f.with_suffix(".partial").replace(f)
            save_json(
                record,
                dict(
                    run=file_digest(path),
                    sha=file_digest(f),
                    ids=ids,
                    steps=counts,
                    initial=[hash_arrays(v["images"][0], v["goal"]) for v in rows],
                ),
            )
            print(name, part, block, len(rows), sum(counts), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--j", type=int, choices=range(1, 4), required=True)
    p.add_argument("--part", type=int, choices=range(PARTS), required=True)
    gather(**vars(p.parse_args()))
