"""Provide one or four photos before the first contact in offline optical play."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from fiberjepa import event_history

from . import (
    analysis,
    event_fit,
    lights,
    lights_fit,
    reference,
)
from . import event_capture as data
from . import event_frames as frames
from . import event_report as score
from . import protocol as p

INTERVALS = {"original": (400, 528), "fresh": (528, 1040)}
LOCK = reference.DIR / "precontact.json"
ROOT = event_fit.ROOT / "precontact"
METHODS = ("single", "first", "carry", "initial", "add", "scan")
N = 4


@contextmanager
def section(key):
    first, end = INTERVALS[key]
    with (
        patch.object(data, "START", first),
        patch.object(data, "END", end),
        patch.object(data, "FULL", ROOT / (key + ".npz")),
    ):
        yield first, end


def spec():
    return dict(
        protocol=data.verify(),
        ranges={k: list(v) for k, v in INTERVALS.items()},
        methods=list(METHODS),
        primary=["fresh", "after", "scan", "carry"],
        frames=N,
        files={
            p0: p.digest(p0)
            for p0 in (
                "experiments/packing/precontact.py",
                "experiments/packing/event_report.py",
                "fiberjepa/switch_vision.py",
            )
        },
    )


def verify():
    p.check(spec() == json.loads(LOCK.read_text()), "New capture settings")
    return p.digest(LOCK)


def select(index):
    start = (index // lights_fit.LENGTH) * lights_fit.LENGTH
    room = index - 1 - start
    p.check((room >= 0).all(), "Early event")
    # For gaps too short to support four extra frames, use each distinct
    # earlier frame once and never duplicate the existing boundary view.
    q = start[:, None] + np.arange(N) * room[:, None] // N
    active = (q < index[:, None] - 1) & np.column_stack(
        [np.ones(len(q), bool), np.diff(q, axis=1) > 0]
    )
    return q, active


def warm(pool, first, end):
    ids = []
    for name in event_fit.RIGS:
        a = pool[name + "_index"]
        ids.append(a[np.r_[True, a[1:] // lights_fit.LENGTH != a[:-1] // lights_fit.LENGTH]])
    a = np.stack(ids, axis=1).ravel()
    np.testing.assert_array_equal(a // lights_fit.LENGTH, np.arange(first, end))
    q, active = select(a)
    with ZipFile(lights_fit.PLAY) as z:
        columns = {
            k: frames.prefix(z, k, end * lights_fit.LENGTH)[np.column_stack([q, a - 1])]
            for k in frames.COLS
        }
    bits = columns["button_states"]
    p.check((bits == bits[:, -1:]).all(), "Board changed before press")
    env = lights.make()
    lights.reset(env, 42, 1)
    lens = frames.Lens(env)
    pics = np.empty((len(q), N, 2, frames.SIDE, frames.SIDE, 3), np.uint8)
    try:
        for j, h in np.ndindex(q.shape):
            env.unwrapped.set_state(*(columns[k][j, h] for k in frames.COLS))
            pics[j, h] = lens.view(j % 2)
    finally:
        lens.close()
        env.close()
    for k, name in enumerate(event_fit.RIGS):
        img = pics[k::2]
        m, _ = event_fit.load(name)
        pool[name + "_indices"] = q[k::2]
        pool[name + "_warm"] = m.votes(img).astype(np.int16)
        pool[name + "_digest"] = np.frombuffer(sha256(img.tobytes()).digest(), np.uint8)
    print("Extra frames", len(q), int(active.sum()), p.key(pics))


def render(key):
    if key == "fresh":
        verify()
    if key == "original":
        with np.load(data.FULL, allow_pickle=False) as f:
            pool = dict(f)
    with section(key) as (first, end):
        if key == "fresh":
            pool = data.build(False)
        warm(pool, first, end)
        ROOT.mkdir(parents=True, exist_ok=True)
        if data.FULL.exists():
            with np.load(data.FULL, allow_pickle=False) as old:
                p.check(set(old) == set(pool), "Different sources")
                for k, v in pool.items():
                    np.testing.assert_array_equal(v, old[k], err_msg=k)
        else:
            with data.FULL.open("xb") as f:
                np.savez_compressed(f, **pool)
        print("Verified", key, p.digest(data.FULL))


def extend(record):
    details, m, _, pred, groups, d = record
    first = np.array([r[0] for r in groups])
    ix, active = select(d["index"][first])
    np.testing.assert_array_equal(ix, d["indices"])
    p.check(
        d["digest"].shape == (32,) and d["digest"].any() and d["warm"].shape == (*ix.shape, 24),
        "Missing images",
    )
    warm = d["warm"] * active[..., None]
    a = warm[:, 0]
    same = event_fit.adjacent(d["index"])
    for mode in ("initial", "add", "scan"):
        x = d["votes"].copy()
        if mode == "initial":
            x[first, 0] = np.where(active[:, 0, None], a, x[first, 0])
        else:
            x[first, 0] += warm.sum(1) if mode == "scan" else a
        pred[mode] = event_history.track(
            m, x, d["press"], same, "first" if mode == "initial" else "carry"
        )[0]
    details.update(frames_added=int(active.sum()), digest=d["digest"].tobytes().hex())
    return record


def summarize(key, write=False):
    if key == "fresh":
        verify()
    truth = lights_fit.verify()[0]
    with section(key):
        a, b = (extend(score.read(True, k, truth)) for k in event_fit.RIGS)
        out = dict(
            digest=p.digest(data.FULL),
            sensors=[v[0] for v in (a, b)],
            conditions={},
            comparisons={},
            draws=score.DRAWS,
            seed=score.SEED,
        )
    raw = {}
    rows = []
    for method in METHODS:
        counts, sets = score.combine(a, b, method, "cross_camera", 1)
        raw[method] = counts
        out["conditions"][method] = score.metrics(counts)
        for s in sets:
            for i, (answer, guess) in enumerate(zip(s["solution"], s["estimate"], strict=True)):
                if answer != guess:
                    rows.append(
                        dict(
                            method=method,
                            pair=s["pair"],
                            contact=i + 1,
                            left=s["ids_a"][i],
                            right=s["ids_b"][i],
                            solution=answer,
                            estimate=guess,
                        )
                    )
    for k in ("initial", "add", "scan"):
        out["comparisons"][k + "_minus_carry"] = score.compare(raw[k], raw["carry"])
    out["comparisons"]["scan_minus_add"] = score.compare(raw["scan"], raw["add"])
    path = reference.DIR / ("precontact_" + key)
    analysis.save(path.with_suffix(".csv"), analysis.csv_text(rows), write)
    out["errors"] = p.digest(path.with_suffix(".csv"))
    analysis.save(path.with_suffix(".json"), out, write)
    print(
        key,
        {k: (v["exact"], v["total"], v["perfect_pairs"]) for k, v in out["conditions"].items()},
        out["comparisons"]["scan_minus_carry"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("render", "report", "lock"))
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    if opts.mode == "lock":
        p.check(not (ROOT / "fresh.npz").exists(), "Test generated")
        with LOCK.open("x") as f:
            json.dump(spec(), f, indent=2)
            f.write("\n")
        print(verify())
    else:
        for key in opts.keys or INTERVALS:
            if opts.mode == "render":
                render(key)
            else:
                summarize(key, opts.write)
