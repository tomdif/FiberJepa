"""Exercise runtime interfaces on pilot and practice starts only. No score is reported."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from fiber.evaluate import solve_batch

from . import actuation, outline_cases, outline_methods, reversal_methods, v2_fit
from . import v2_panels as env
from .transcript import check
from .transfer import setup
from .turn_return import GOAL, Arcs
from .v2_lock import signature


def run(who, db, p):
    source = actuation.Scenes(db, p) if p in env.ACTUATION else db
    offset = GOAL if p in env.ACTUATION else 1
    with env.pool(p, 8, True) as group:
        data, _ = solve_batch(
            who,
            source,
            source.rows[:8],
            71,
            d=offset,
            budget=90,
            commit=who.step,
            history=False,
            save_actions=True,
            pool=group,
        )
    with env.pool(p, 8, False) as group:
        for j, (r, e) in enumerate(zip(data, group, strict=True)):
            db.configure(e, r["row"], offset, 71 + j)
            u = np.asarray(r["actions"])
            if p in env.ACTUATION:
                u = actuation.apply(u, p, r["episode"])
            first = 0
            for t, a in enumerate(u, 1):
                _, _, done, stop, _ = e.step(a)
                check(not stop, "Truncated")
                if done:
                    first = t
                    break
            check(first == r["first_hit"], "Practice simulation mismatch")
    check(len(signature(who.meta)) == 64, "Metadata")
    return data


@torch.inference_mode()
def check_all(file):
    # A fresh pilot stream uses no held evaluation rows.
    with env.pool("standard", 1, False) as native:
        rows, rgb = outline_cases.process(native[0], "standard", 1, True)
    db = env.Pairs("tilt_standard", rows, rgb)
    practice = Arcs("practice")
    # Sample from several motion groups, preserving case identity.
    practice.rows = practice.rows[[0, 1, 64, 65, 128, 129, 192, 193]]
    for step in (5, 10):
        for k in outline_methods.METHODS:
            src = outline_methods.source(k, 0) if k in ("previous", "contact", "aligned") else file
            who = outline_methods.build(k, src, step)
            run(who, db, "tilt_standard")
            print("checked", step, k, flush=True)
        results = {}
        for k in reversal_methods.METHODS:
            src = reversal_methods.source(k, 0) if k == "previous" else file
            who = reversal_methods.build(k, src, step)
            results[k] = run(who, practice, "shift")
            print("checked", step, k, flush=True)
        for a, b in zip(results["ordinary"], results["paired"], strict=True):
            check(a["actions"][: 40 + step] == b["actions"][: 40 + step], "Prefix mismatch")
        print("shared histories checked", step, flush=True)


if __name__ == "__main__":
    setup()
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "draft.pt"
        torch.save(v2_fit.compose(0, "both"), file)
        check_all(file)
