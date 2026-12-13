"""Replay released commands once for an interactive comparison.

This post-study program reads simulator state for display only. It cannot run
a policy and its outputs do not enter training, search or grading.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .challenge import digest
from .transcript import ROOT, check, inventory, read, sha
from .turn_lock import filename, lock
from .turn_reference import PEERS
from .turn_report import BASE, EXTRA, reference, shape
from .turn_return import BUDGET, GOAL, Arcs, read_cases
from .turn_test import commands

DEST = ROOT / "turn-view"


def trajectory(k, s):
    return Path(k) / f"{s}.npz"


def table(external):
    with (EXTRA if external else BASE).open() as f:
        reader = csv.DictReader(f)
        return {(r["method"], int(r["fit"]), int(r["index"])): r for r in reader}


def ok(state, goal):
    """Apply the native criteria jointly at each command."""
    d = state - goal
    angle = np.abs(d[:, 4])
    return (np.linalg.norm(d[:, :4], axis=1) < 20) & (
        np.minimum(angle, 2 * np.pi - angle) < np.deg2rad(20)
    )


def geometry(env):
    block = env.block
    shapes = sorted(
        [tuple((float(v.x), float(v.y)) for v in p.get_vertices()) for p in block.shapes]
    )
    check(
        shapes
        == [((-60, 0), (60, 0), (60, 30), (-60, 30)), ((-15, 30), (15, 30), (15, 120), (-15, 120))],
        "Different object",
    )
    check([float(v.radius) for v in env.agent.shapes] == [15.0], "Different marker")


def verify(data, k, s, cases, ledger):
    methods, seeds, ids, _, _ = shape(k in PEERS)
    check(k in methods and s in seeds, "Variant")
    xy, contacts, offsets = (data[q] for q in ("states", "contact", "offsets"))
    check(
        xy.ndim == 2 and xy.shape[1] == 5 and xy.dtype == np.float64 and np.isfinite(xy).all(),
        "Poses",
    )
    check(contacts.shape == (len(xy),) and contacts.dtype == np.bool_, "Contacts")
    check(len(offsets) == len(ids) + 1 and offsets[0] == 0 and offsets[-1] == len(xy), "Boundaries")
    check(np.array_equal(data["index"], ids), "Sample")
    for i, l, r in zip(ids, offsets[:-1], offsets[1:], strict=True):
        first = int(ledger[k, s, i]["first"])
        row = cases[i]
        check(1 < r - l <= BUDGET + 1 and r - l == (first or BUDGET) + 1, "Truncation")
        check(np.allclose(xy[l], row["initial"][:5], rtol=0, atol=1e-8), "Start pose")
        solved = np.flatnonzero(ok(xy[l + 1 : r], np.asarray(row["goal"][:5]))) + 1
        check(solved.tolist() == ([first] if first else []), "First joint hit")
    return len(xy) - len(ids)


def generate(env, db, k, s, key, registry, ledger, dest):
    external = k in PEERS
    _, _, ids, base, _ = shape(external)
    file = base / (f"{k}_{s}.json" if external else filename(k, s))
    check(digest(file) == registry[str(file)]["sha256"], "Source file")
    doc = read(file)
    check(doc["config"]["lock"] == key, "Study")
    records = doc["rows" if external else "records"]
    offsets = [0]
    positions = []
    contact = []
    for item, i in zip(records, ids, strict=True):
        row = ledger[k, s, i]
        hit = int(row["first"])
        field = "digest" if external else "actions_sha256"
        check(row["digest"] == item[field], "Trajectory identity")
        u = reference(item, i) if external else commands(item, i, k).astype(np.float64)
        db.configure(env, i * (GOAL + 1), GOAL, 0)
        positions.append(env._get_obs()[:5].copy())
        contact.append(False)
        if len(offsets) == 1:
            geometry(env)
        for j, a in enumerate(u, 1):
            obs, _, term, stop, info = env.step(a)
            check(not stop and term == (hit == j), f"Grade on {k}/{s}/{i}/{j}")
            positions.append(obs["state"][:5].copy())
            contact.append(bool(info["n_contacts"] > 0))
        offsets.append(len(positions))
    values = dict(
        index=np.asarray(ids),
        offsets=np.asarray(offsets),
        states=np.stack(positions),
        contact=np.array(contact),
    )
    count = verify(values, k, s, db.source, ledger)
    out = dest / trajectory(k, s)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        with np.load(out, allow_pickle=False) as f:
            check(
                set(f.files) == set(values)
                and all(np.array_equal(f[c], v) for c, v in values.items()),
                "Changed movie",
            )
    else:
        with out.open("xb") as f:
            np.savez_compressed(f, **values)
    print(k, s, len(ids), count, sha(out.read_bytes()), flush=True)


def run(action, methods, seeds, external, dest):
    options, fits, _, _, tag = shape(external)
    methods = methods or options
    seeds = seeds or fits
    check(set(methods) <= set(options) and set(seeds) <= set(fits), "Wrong panel")
    registry = inventory(tag)
    _, key = lock()
    ledger = table(external)
    if action == "verify":
        cases, _ = read_cases("independent")
        for k in methods:
            for s in seeds:
                with np.load(dest / trajectory(k, s), allow_pickle=False) as f:
                    print(k, s, verify(dict(f), k, s, cases, ledger))
        return
    from .transfer import pool, setup

    setup()
    db = Arcs("independent")
    with pool(db.panel, 1) as envs:
        for k in methods:
            for s in seeds:
                generate(envs[0], db, k, s, key, registry, ledger, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("generate", "verify"))
    p.add_argument("--methods", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--external", action="store_true")
    p.add_argument("--dest", type=Path, default=DEST)
    run(**vars(p.parse_args()))
