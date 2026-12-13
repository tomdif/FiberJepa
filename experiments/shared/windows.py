"""Additional episodes for a separate check of command schedules."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .transcript import DOCS, check, emit, sha
from .transfer import Endpoints
from .transfer_draw import EXTRA, GOAL, PUSH, ROOM
from .transfer_lock import draws

FOLDER = DOCS / "deadlines"
CACHE = Path("scratch/final-entries")
SIZES = {PUSH: 834, ROOM: 856}
SELECTION = {PUSH: 82110072, ROOM: 72161109}
FIELDS = ("index", "episode", "start", "row", "family", "current", "goal", "init")


def push():
    from fiber.data import Archive

    from . import distance, offprefix
    from .partition import partition
    from .strain import source

    with Archive("pusht") as db:
        dev, first, f = distance.panels(db)
        a, b, _ = offprefix.panels(db)
        ep = db.episodes
        train, reserve = partition("pusht", ep)
        exclude = ep.ep[np.r_[a, b, dev, first]]
        mask = source(db) & (ep.lengths > GOAL) & ~np.isin(f, f[np.r_[train, ep.ep[dev]]])
        mask[exclude] = False
        pool = np.flatnonzero(mask)
        check(not np.isin(pool, np.r_[train, reserve, exclude]).any(), "Old sources")
        rng = np.random.default_rng(SELECTION[PUSH])
        ids = rng.permutation(pool)
        starts = rng.integers(0, ep.lengths[ids] - GOAL)
        rows = ep.offsets[ids] + starts
        slots = rows[:, None] + np.array([0, GOAL])[None]
        frames = np.concatenate([db.frames(z) for z in np.array_split(slots.ravel(), 32)])
        return dict(
            row=rows,
            episode=ids,
            start=starts,
            family=f[ids],
            frames=frames.reshape(len(rows), 2, 224, 224, 3),
            state=db._f["state"][:][slots],
        )


def rooms():
    import h5py
    import hdf5plugin  # noqa: F401

    from .breadth import DATA, EXCLUDE, sample

    with h5py.File(DATA, "r") as file:
        st = file["state"][:].reshape(3750, 401, 2)
        opposite = ((st[:, :-GOAL] > 112) != (st[:, GOAL:] > 112)).all(2)
        pool = opposite.any(1)
        pool[:EXCLUDE] = False
        pool[sample(st)[:, 0]] = False
        rng = np.random.default_rng(SELECTION[ROOM])
        ids = rng.permutation(np.flatnonzero(pool))
        starts = np.asarray([rng.choice(np.flatnonzero(opposite[i])) for i in ids])
        rows = ids * 401 + starts
        slots = rows[:, None] + np.array([0, GOAL])[None]
        fields = {}
        for name in ("pixels", "state", *EXTRA):
            output = np.stack([[file[name][j] for j in both] for both in slots])
            if name == "distractor_xy":
                check(output.shape == (len(ids), 2, 1, 2), "Actors")
                output = np.pad(
                    output, ((0, 0), (0, 0), (0, 4), (0, 0)), constant_values=np.nan
                ).astype(np.float64)
            fields[name] = output
        check(np.array_equal(*fields["closed_door_idx"].swapaxes(0, 1)), "Door")
        return dict(
            row=rows, episode=ids, start=starts, family=ids, frames=fields.pop("pixels"), **fields
        )


def ledger(panel, data):
    images = data["frames"]
    n = SIZES[panel]
    check(images.shape == (n, 2, 224, 224, 3) and images.dtype == np.uint8, "RGB")
    keys = ("state", *EXTRA) if panel == ROOM else ("state",)
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(FIELDS)
    for i, (x, y) in enumerate(images):
        z = b"".join(data[k][i].astype("<f8").tobytes() for k in keys)
        w.writerow(
            [i, *(int(data[k][i]) for k in FIELDS[1:5]), sha(x.tobytes()), sha(y.tobytes()), sha(z)]
        )
    return text.getvalue()


def cases(panel):
    with (FOLDER / (panel + ".csv")).open() as f:
        inp = csv.DictReader(f)
        check(tuple(inp.fieldnames) == FIELDS, "Source structure")
        table = [{k: int(v) if k in FIELDS[:5] else v for k, v in r.items()} for r in inp]
    n = SIZES[panel]
    check([r["index"] for r in table] == list(range(n)), "Order")
    ids = {r["episode"] for r in table}
    earlier = draws(panel) + draws(panel, True)
    check(len(ids) == n and ids.isdisjoint(r["episode"] for r in earlier), "Episode reuse")
    pairs = {(r["current"], r["goal"]) for r in table}
    check(
        len(pairs) == n and pairs.isdisjoint((r["current"], r["goal"]) for r in earlier),
        "Pair reuse",
    )
    return table


class Entries(Endpoints):
    def __init__(self, panel):
        self.panel = panel
        self.task = "fourroom" if panel == ROOM else "pusht"
        with np.load(CACHE / (panel + ".npz"), allow_pickle=False) as f:
            self.arr = dict(f)
        text = ledger(panel, self.arr)
        emit(FOLDER / (panel + ".csv"), text)
        self.digest = sha(text.encode())
        self.rows = np.arange(SIZES[panel]) * (GOAL + 1)
        self.episodes = SimpleNamespace(
            ep=np.repeat(self.arr["episode"], GOAL + 1), st=np.repeat(self.arr["start"], GOAL + 1)
        )


def export(panel, write):
    arrays = (push if panel == PUSH else rooms)()
    text = ledger(panel, arrays)
    FOLDER.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    panel_file = FOLDER / (panel + ".csv")
    emit(panel_file, text, write and not panel_file.exists())
    info = cases(panel)
    path = CACHE / (panel + ".npz")
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **arrays)
    db = Entries(panel)
    check(
        all(np.array_equal(db.arr[k], v, equal_nan=True) for k, v in arrays.items()), "Changed data"
    )

    def frames(s):
        return {r[k] for r in s for k in ("current", "goal")}

    print(
        panel,
        len(info),
        len({r["family"] for r in info}),
        "internal repeats",
        2 * len(info) - len(frames(info)),
        "prior endpoints",
        len(frames(info) & frames(draws(panel) + draws(panel, True))),
        db.digest,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    for panel in SIZES:
        export(panel, a.write)
