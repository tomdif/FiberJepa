"""Run two image-only observer choices on four hundred new eight-cube resets.

Reuse the locked simulator and replay loop unchanged. Each worker installs
one scoped reset stream and the selected observer, then restores both.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from . import protocol as p
from . import seam_pilot, seams, trial, visual
from . import visual_study as src

LOCK = Path("benchmarks/packing/seams.json")
ROOT = p.ROOT / "seams"
N = 8
SALT = 704790549
ARMS = {
    "raw2": ("two", False),
    "clean2": ("two", True),
    "raw4": ("pictures", False),
    "clean4": ("pictures", True),
}


def reset_seed(group, task, index, split):
    p.check(
        split == src.sparse.SPLIT
        and group in p.GROUPS
        and task in range(1, 6)
        and index in range(10),
        "Unexpected split",
    )
    return int(np.random.SeedSequence([SALT, group, task, index]).generate_state(1)[0])


def spec():
    keys = [(g, t, i) for t in range(1, 6) for g in p.GROUPS for i in range(10)]
    ids = [reset_seed(*k, src.sparse.SPLIT) for k in keys]
    old = {p.seed_for(*k, s) for s in ("development", "evaluation", "replication") for k in keys}
    p.check(len(set(ids)) == 400 and not old.intersection(ids), "Repeated seed")
    return dict(
        parent=src.verify(),
        source=p.digest(__file__),
        pilot=p.digest(seam_pilot.__file__),
        method=p.digest(seams.__file__),
        modes={m: list(s) for m, s in ARMS.items()},
        salt=SALT,
        seed_hash=p.key(np.asarray(ids, dtype="<u4")),
        primary=["clean2", "raw2", "success_points"],
    )


def verify():
    p.check(spec() == json.loads(LOCK.read_text()), "Camera study changed")
    return p.digest(LOCK)


@contextmanager
def treatment(arm):
    mode, filtered = ARMS[arm]
    who = seam_pilot.Filter if filtered else visual.Visual
    with (
        patch.object(p, "seed_for", reset_seed),
        patch.object(visual, "Visual", who),
        patch.object(src, "snapshot", return_value=None),
    ):
        yield mode


def paths(m, g, t):
    f = ROOT / m / f"{g}_{t}"
    return tuple(f.with_suffix(ext) for ext in (".npz", ".json", ".replay", ".reconstructed"))


def repeat(env, cam, mode, g, t, i, clean, tape):
    # Enforce the image boundary. Replay also applies the same observer to
    # every regenerated frame, independently of the action selector.
    frames = []

    def camera():
        x = cam()
        if tape is not None:
            frames.append(src.keep(x, mode))
        return x

    d = src.episode(env, camera, mode, N, g, t, i, tape)
    b = env.unwrapped
    d["sites"] = b._data.mocap_pos[b._cube_target_mocap_ids].copy()
    if tape is not None:
        p.check(len(frames) == 1 + len(tape["scan"]), "Wrong frame count")
        detector = seams.measure if clean else src.sight.detect
        target = detector(frames[0], N)
        np.testing.assert_array_equal((target[:, :3] - visual.ORIGIN) * 10, d["issued_goal"])
        prev = None
        for images, est in zip(frames[1:], tape["estimates"], strict=True):
            prev = detector(images, N, prev)
            np.testing.assert_array_equal(prev, est)
    return d


def check(d, m, g, t):
    with treatment(m) as mode:
        src.check(d, mode, N, g, t)
    p.check(d["sites"].shape == (10, N, 3), "Missing physical goals")
    err = np.linalg.norm(
        d["end"][:, 19:].reshape(10, N, 9)[:, :, :3] * 0.1 + visual.ORIGIN - d["sites"], axis=-1
    )
    np.testing.assert_array_equal((err <= 0.04).all(1), d["solved"])


def receipt(d, filename, key):
    return dict(
        lock=p.digest(LOCK), data=p.digest(filename), starts=trial.identities(d), key=list(key)
    )


def read(m, g, t):
    f, h, _, _ = paths(m, g, t)
    with np.load(f, allow_pickle=False) as z:
        d = dict(z)
    p.check(json.loads(h.read_text()) == receipt(d, f, (m, g, t)), "Changed data")
    check(d, m, g, t)
    return d


def replay_stamp(d, h):
    return dict(src.stamp(d, h), estimates=p.key(d["estimates"], d["issued_goal"], d["sites"]))


def proof(d, h):
    return dict(replay_stamp(d, h), proposed=p.key(d["chunks"], d["arm"]))


def run_one(job):
    cv2.setNumThreads(1)
    op, m, g, t = job
    f, h, a, r = paths(m, g, t)
    if h.exists():
        d = read(m, g, t)
    else:
        p.check(op == "run", "Missing run")
        env, cam = src.fixture(N)
        with treatment(m) as mode:
            d = src.pack([repeat(env, cam, mode, g, t, i, ARMS[m][1], None) for i in range(10)])
        check(d, m, g, t)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".part")
        with tmp.open("wb") as fp:
            np.savez_compressed(fp, **d)
        tmp.replace(f)
        src.base.emit(h, receipt(d, f, (m, g, t)))
    if op == "replay":
        env, cam = src.fixture(N)
        with treatment(m) as mode:
            rebuilt = src.pack(
                [
                    repeat(env, cam, mode, g, t, i, ARMS[m][1], tape)
                    for i, tape in enumerate(src.unpack(d))
                ]
            )
        p.check(set(rebuilt) == set(d), "Field coverage")
        for k in rebuilt:
            np.testing.assert_array_equal(rebuilt[k], d[k], err_msg=k)
        src.base.emit(a, replay_stamp(d, h))
        if g == p.GROUPS[0]:
            for tape in src.unpack(d):
                src.reconstruct(N, tape)
            src.base.emit(r, proof(d, h))
    return m, g, t, int(d["solved"].sum()), int(d["length"].sum()), int(d["misses"].sum())


def main(op, workers):
    if op == "lock":
        p.check(not ROOT.exists(), "Already started")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
        print(verify())
        return
    verify()
    jobs = [(op, m, g, t) for g in p.GROUPS for t in range(1, 6) for m in ARMS]
    start = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for j, row in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"{j}/{len(jobs)}", op, *row, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("lock", "run", "replay"))
    q.add_argument("--workers", type=int, default=1)
    a = q.parse_args()
    main(a.op, a.workers)
