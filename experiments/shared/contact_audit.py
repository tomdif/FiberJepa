"""Diagnostic replay only. The planner never sees this module or the stored measurements."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .exploration import trial
from .transcript import EVAL, FITS, ROOT, check, emit, inventory, read, sha
from .transfer import PUSH, SEED, Endpoints, receipt, setup

OUT = ROOT / "diagnosis"
GROUPS = ("long", "public", "short", "ten")
LIMITS = {"long": 90, "public": 90, "short": 50, "ten": 90}
ARMS = {
    "long": ("unified",),
    "short": ("unified",),
    "public": ("unified", "held_frame"),
    "ten": ("selected", "other", "held_frame", "regular"),
}
SOURCES = {
    "long": "shared-transfer",
    "short": "unified-public",
    "public": "unified-public",
    "ten": "unified-sparse",
}
N = {"long": 1024, "public": 50, "short": 100, "ten": 834}
COLUMNS = ("finger", "block", "angle_deg", "contact")


def path(group, fit, arm, e):
    if group == "long":
        return ROOT / "transfer" / PUSH / str(fit) / (arm + ".json")
    if group == "ten":
        return ROOT / "interval-test" / PUSH / str(fit) / (arm + ".json")
    base = ROOT / "unified-public"
    if group == "short":
        return base / "familiar" / "pusht" / str(fit) / f"official_{e}.json"
    return base / "horizon" / "pusht" / f"{arm}_{fit}.json"


def grid(group):
    trials = EVAL if group == "short" else (42,) if group == "public" else (SEED[PUSH],)
    return [(group, s, k, e) for s in FITS for k in ARMS[group] for e in trials]


def relative(group, fit, arm, e):
    return Path(group) / f"{fit}_{arm}_{e}.json"


def events(state, goal, contact):
    d = np.asarray(state, dtype=float) - np.asarray(goal, dtype=float)
    delta = abs(d[4])
    turn = min(delta, 2 * np.pi - delta)
    check(turn >= -1e-6, "Wrapped angle")
    return [
        float(np.linalg.norm(d[:2])),
        float(np.linalg.norm(d[2:4])),
        float(np.rad2deg(turn)),
        int(contact),
    ]


def goal_met(entry):
    q, b, r, _ = entry
    return bool(np.hypot(q, b) < 20 and r < 20)


@contextmanager
def environment(group):
    from fiber.evaluate import close_env, make_env

    if group == "public":
        from fiber.hbench import make

        from .horizon import Images

        data = Images("pusht")
        env = make("pusht")
    else:
        env = make_env("pusht")
        if group == "short":
            from fiber.data import Archive

            data = Archive("pusht")
        elif group == "long":
            data = Endpoints(PUSH)
        else:
            from .windows import Entries

            data = Entries(PUSH)
    try:
        yield data, env
    finally:
        close_env(env)
        if group == "short":
            data.close()


def trace(group, s, k, e, db, env, manifest):
    file = path(group, s, k, e)
    proof = file.with_suffix(".verified.json")
    for f in (file, proof):
        check(sha(f.read_bytes()) == manifest[str(f)]["sha256"], "Original release")
    obj = read(file)
    rows = obj["records"]
    signed = read(proof)
    check(signed == receipt(file, signed["lock"], rows) and len(rows) == N[group], "Source traces")
    offset = 25 if group == "short" else 75
    records = []
    for j, r in enumerate(rows):
        first = trial(r, 2, LIMITS[group])
        row = r["row"] if group == "short" else int(db.rows[j])
        db.configure(env, row, offset, e + j)
        goal = env.goal_state.copy()
        initial = events(env._get_obs(), goal, 0)
        history = []
        for i, u in enumerate(np.asarray(r["actions"], dtype="<f4"), 1):
            obs, _, hit, truncated, info = env.step(u.astype(float))
            item = events(obs["state"], goal, info["n_contacts"] > 0)
            check(
                not truncated and goal_met(item) == hit == (first == i), "Independent native grade"
            )
            history.append(item)
        records.append(
            dict(
                index=j,
                row=r["row"],
                episode=r["episode"],
                start=r["start"],
                first=first,
                actions=r["actions_sha256"],
                initial=initial,
                steps=history,
            )
        )
    return dict(trace=str(file), source=signed, columns=list(COLUMNS), records=records)


def run(group, dest, write):
    setup()
    manifest = inventory(SOURCES[group])
    with environment(group) as (db, env):
        for args in grid(group):
            obj = trace(*args, db, env, manifest)
            file = dest / relative(*args)
            file.parent.mkdir(parents=True, exist_ok=True)
            emit(file, obj, write and not file.exists())
            print(file, len(obj["records"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    run(**vars(parser.parse_args()))
