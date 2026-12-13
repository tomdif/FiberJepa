"""Restore the development simulators and replay the complete FiberOne archive."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

from .discovery import parts
from .transcript import ROOT, TASKS, check, emit, read, sha
from .transfer import receipt, setup

VARIANTS = ("paired", "absolute", "no_code")
CORE = ("second", "draw", "smooth", "flow", "arc")
EXTRA = ("arcflow", "arcwide", "double", "focuswide", "last")
EXTENDED = ("braced", "end", "focus")
PANELS = (*TASKS, "practice", "extension")


def base(v):
    return "one_" + v + "_0_0"


def tracker(v):
    return "tracker_" + base(v) + "_local"


def settings(v, panel):
    rules = list(CORE)
    if v == "paired":
        rules.extend(EXTRA)
    if panel in TASKS:
        rules.append("untouched")
        if v == "paired":
            rules.extend(EXTENDED)
    return rules


def rel(v, p, k):
    if p == "practice":
        return Path("arrangements/practice") / tracker(v) / (k + ".json")
    if p == "extension":
        return Path(p) / tracker(v) / k / "cold/pusht.json"
    return Path("development") / tracker(v) / k / "cold" / (p + ".json")


def proof(v, p):
    return Path("one-replay") / v / (p + ".json")


def record(v, path, doc):
    _, k, t, h = parts(path)
    cfg = doc["config"]
    check((k, t, h) == (cfg["variant"], cfg["task"], cfg["history"]) and not h, "Recorded case")
    check(cfg["policy"]["variant"] == "tracker" and cfg["policy"]["commit"] == 5, "Policy")
    return receipt(ROOT / path, cfg["policy"]["ckpt"], doc["records"]) | {"variant": v}


@contextmanager
def scenes(p):
    from fiber.data import Archive

    from .develop import SEED, starts
    from .extra import SEED as EXTRA_SEED
    from .offprefix import panels
    from .practice import Scenes

    if p == "practice":
        db = Scenes(p)
        yield db, db.rows, 0
    elif p == "extension":
        with Archive("pusht") as db:
            yield db, panels(db)[0], EXTRA_SEED
    else:
        with Archive(p) as db:
            yield db, starts(db), SEED


def run(variants, panels, write):
    from .confirm import replay

    setup()
    for p in panels:
        with scenes(p) as (db, rows, seed):
            for v in variants:
                results = {}
                n = 0
                for k in settings(v, p):
                    path = rel(v, p, k)
                    doc = read(ROOT / path)
                    replay(db, rows, doc["records"], seed, doc["config"]["batch"], True)
                    results[str(path)] = record(v, path, doc)
                    n += len(rows)
                dest = ROOT / proof(v, p)
                dest.parent.mkdir(parents=True, exist_ok=True)
                emit(dest, results, write)
                print(v, p, n, sha(dest.read_bytes()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    p.add_argument("--write", action="store_true")
    run(**vars(p.parse_args()))
