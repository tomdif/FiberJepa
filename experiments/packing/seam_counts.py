"""Replicate the same two- and four-camera optical intervention at two larger counts."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from . import protocol as p
from . import seam_study as study

SIZES = (12, 16)
LOCK = Path("benchmarks/packing/seam_counts.json")
ROOT = p.ROOT / "seam_counts"
SALTS = {12: 883638423, 16: 723708748}


@contextmanager
def settings(n):
    p.check(n in SIZES, "Wrong cube count")
    with patch.multiple(study, N=n, LOCK=LOCK, ROOT=ROOT / ("cube" + str(n)), SALT=SALTS[n]):
        yield


def specification():
    locks = {}
    for n in SIZES:
        with settings(n):
            locks[str(n)] = study.spec()
    return dict(
        previous=study.verify(),
        program=p.digest(__file__),
        sizes=locks,
        primary="clean2_minus_raw2",
    )


def verify():
    p.check(specification() == json.loads(LOCK.read_text()), "Changed protocol")
    return p.digest(LOCK)


def observe(item):
    n, job = item
    with settings(n):
        return study.run_one(job)


def main(op, sizes, workers):
    if op == "lock":
        p.check(not ROOT.exists(), "Study started")
        with LOCK.open("x") as f:
            json.dump(specification(), f, indent=2)
            f.write("\n")
        print(verify())
        return
    verify()
    for n in sizes:
        jobs = [(n, (op, m, g, t)) for g in p.GROUPS for t in range(1, 6) for m in study.ARMS]
        start = time.monotonic()
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            for j, row in enumerate(pool.imap_unordered(observe, jobs), 1):
                print(
                    f"{j}/{len(jobs)}", op, n, *row, round(time.monotonic() - start, 1), flush=True
                )


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("op", choices=("lock", "run", "replay"))
    q.add_argument("--sizes", nargs="+", choices=SIZES, type=int, default=SIZES)
    q.add_argument("--workers", type=int, default=1)
    a = q.parse_args()
    main(a.op, a.sizes, a.workers)
