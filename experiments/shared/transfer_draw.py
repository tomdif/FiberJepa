"""Select long unseen episodes once, without a planner or simulator rollout.

Only the evaluator reads the private endpoint cache. Commit the frame hashes
and source indices, leaving the original images and states in their archives.
"""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from .transcript import DOCS, check, emit, sha

CACHE = Path("scratch/unified-pairs")
BASE = DOCS / "transfer"
PUSH = "distance"
ROOM = "breadth"
N = {PUSH: 1024, ROOM: 512}
GOAL = 75
FIELDS = (
    "index",
    "row",
    "episode",
    "start",
    "family",
    "practice",
    "reserve",
    "current",
    "goal",
    "init",
)
EXTRA = ("closed_door_idx", "distractor_xy")


def pushes(development):
    from fiber.data import Archive

    from . import distance, offprefix
    from .develop import starts
    from .partition import partition

    with Archive("pusht") as db:
        dev, test, family = distance.panels(db)
        a, b, _ = offprefix.panels(db)
        ep = db.episodes
        train, held = partition("pusht", ep)
        practice = ep.ep[np.r_[a, starts(db), dev]]
        reserve = np.r_[held, ep.ep[b]]
        check(not np.isin(family[ep.ep[test]], family[train]).any(), "Training layouts")
        check(not np.isin(ep.ep[test], np.r_[practice, reserve]).any(), "Used episode")
        rows = dev if development else test
        ids = np.stack((rows, rows + GOAL), 1)
        frames = np.concatenate([db.frames(q) for q in np.array_split(ids.ravel(), 32)])
        source = ep.ep[rows]
        states = db._f["state"][:]
        return dict(
            row=rows,
            episode=source,
            start=ep.st[rows],
            family=family[source],
            practice=np.isin(family[source], family[practice]),
            reserve=np.isin(family[source], family[reserve]),
            frames=frames.reshape(len(ids), 2, 224, 224, 3),
            state=states[ids],
        )


def rooms(development):
    from .breadth import Archive

    db = Archive(dev=development)
    episodes = db.episodes.ep[db.rows]
    starts = db.episodes.st[db.rows]
    return dict(
        row=episodes * 401 + starts,
        episode=episodes,
        start=starts,
        family=episodes,
        practice=np.zeros(len(episodes), bool),
        reserve=np.zeros(len(episodes), bool),
        frames=np.stack([c["pixels"] for c in db.cases]),
        **{k: np.stack([c[k] for c in db.cases]) for k in ("state", *EXTRA)},
    )


def rows_of(panel, data, development=False):
    n = N[panel] // (8 if development else 1)
    frames = data["frames"]
    check(frames.shape == (n, 2, 224, 224, 3) and frames.dtype == np.uint8, "Frames")
    check(len(set(data["episode"])) == n and len(set(data["row"])) == n, "Distinct sources")
    handle = io.StringIO()
    w = csv.writer(handle, lineterminator="\n")
    w.writerow(FIELDS)
    names = ("state", *EXTRA) if panel == ROOM else ("state",)
    for j, (current, goal) in enumerate(frames):
        state = b"".join(np.asarray(data[k][j], dtype="<f8").tobytes() for k in names)
        w.writerow(
            [
                j,
                *(int(data[k][j]) for k in FIELDS[1:7]),
                sha(current.tobytes()),
                sha(goal.tobytes()),
                sha(state),
            ]
        )
    return handle.getvalue()


def name(panel, dev):
    return ("practice-" if dev else "") + panel


def cache(panel, dev):
    return CACHE / (name(panel, dev) + ".npz")


def load(panel, dev=False):
    with np.load(cache(panel, dev), allow_pickle=False) as f:
        d = dict(f)
    text = rows_of(panel, d, dev)
    emit(BASE / (name(panel, dev) + ".csv"), text)
    return d, sha(text.encode())


def export(panel, dev, write):
    d = (pushes if panel == PUSH else rooms)(dev)
    text = rows_of(panel, d, dev)
    BASE.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    file = BASE / (name(panel, dev) + ".csv")
    emit(file, text, write=write and not file.exists())
    output = cache(panel, dev)
    if not output.exists():
        with output.open("xb") as f:
            np.savez_compressed(f, **d)
    checked, key = load(panel, dev)
    check(
        all(np.array_equal(checked[k], v, equal_nan=True) for k, v in d.items()), "Stale endpoints"
    )
    p, r = d["practice"], d["reserve"]
    print(
        file,
        key,
        len(p),
        "groups",
        len(set(d["family"])),
        "from practice",
        p.sum(),
        "from reserve",
        r.sum(),
        "neither",
        (~p & ~r).sum(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--panels", nargs="+", choices=N, default=tuple(N))
    args = p.parse_args()
    for key in args.panels:
        for practice in (True, False):
            export(key, practice, args.write)
