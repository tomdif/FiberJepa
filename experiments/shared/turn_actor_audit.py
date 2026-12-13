"""Audit the unusually low Direct result on constructed PushT goals."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .transcript import FITS, check, emit, read, sha
from .turn_lock import OUT, filename, lock
from .turn_methods import E5
from .turn_return import BATCH, FOLDER, GOAL, Arcs
from .turn_test import commands

RECORD = FOLDER / "actor-check.json"


def first_block(policy, db):
    from fiber.evaluate import Observations

    from .peer import Peer

    result = []
    for i in range(0, len(db.rows), BATCH):
        u = db.rows[i : i + BATCH]
        obs = Observations(
            db.frames(u), db.frames(u + GOAL), np.zeros((len(u), 5, 2), np.float32), False
        )
        result.extend(Peer.__call__(policy, obs))
    return result


def differences(left, right, length):
    n = changed = 0
    max_error = 0.0
    for a, b in zip(left, right, strict=True):
        t = min(len(a), len(b), length)
        err = float(np.abs(a[:t] - b[:t]).max())
        changed += int(err > 0)
        n += t
        max_error = max(max_error, err)
    return dict(commands=n, changed=changed, maximum=max_error)


def audit(raw, rerun=False):
    study, key = lock()
    if rerun:
        from .practice import peer
        from .transfer import setup

        setup()
        db = Arcs("independent")
        check(db.digest == study["source"], "Inputs")
    data = {}
    for s in FITS:
        tapes = {}
        summaries = {}
        for k in E5:
            path = raw / filename(k, s)
            obj = read(path)
            check(obj["config"]["lock"] == key and len(obj["records"]) == study["n"], "Source")
            paths = [commands(v, i, k) for i, v in enumerate(obj["records"])]
            tapes[k] = paths
            distance = np.array([float(np.linalg.norm(a, axis=1).sum()) for a in paths])
            u = np.concatenate(paths)
            summaries[k] = dict(
                file=sha(path.read_bytes()),
                sequences=len(paths),
                stationary=int((distance == 0).sum()),
                commands=len(u),
                mean_norm=round(float(np.mean(np.linalg.norm(u, axis=1))), 7),
                maximum=float(np.abs(u).max()),
            )
        checks = dict(
            first_five=differences(tapes["e5"], tapes["e5_direct"], 5),
            first_ten=differences(tapes["e5_ten"], tapes["e5_direct"], 10),
        )
        if rerun:
            agent = peer(s, "cuda")
            all_paths = first_block(agent, db)
            checks["public_adapter"] = differences(tapes["e5_direct"], all_paths, 25)
        data[str(s)] = dict(tapes=summaries, checks=checks)
    return dict(lock=key, results=data)


def main(raw, rerun, write):
    check(rerun or not write, "Need the reference checkpoints")
    result = audit(raw, rerun)
    if rerun:
        emit(RECORD, result, write)
    else:
        previous = read(RECORD)
        for s in FITS:
            previous["results"][str(s)]["checks"].pop("public_adapter")
        check(previous == result, "Prefix checks changed")
    print([c["checks"] for c in result["results"].values()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=OUT)
    cli.add_argument("--rerun", action="store_true")
    cli.add_argument("--write", action="store_true")
    main(**vars(cli.parse_args()))
