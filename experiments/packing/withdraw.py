"""Leave extra headroom for drift before the same 25 quiet commands.

Test on an independent repeat stream. The controller sees only the official
state and goal. The grading function, trigger distance and limit remain the
same as in the first procedural experiment.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import time
from pathlib import Path

import numpy as np

from . import dense, layouts, trial
from . import protocol as p

LOCK = Path("benchmarks/packing/withdraw.json")
ROOT = p.ROOT / "withdraw"
ARMS = ("original", "raised")
HEIGHT = 0.24
MIN_HEIGHT = 0.23
MAX_LIFT = 16


def plan():
    return dict(
        arms=list(ARMS),
        base=dense.verify(),
        script=p.digest(__file__),
        size=32,
        split="repeat",
        target=HEIGHT,
        threshold=MIN_HEIGHT,
        max_extra=MAX_LIFT,
        primary="settled",
        comparison="paired",
    )


def verify():
    p.check(json.loads(LOCK.read_text()) == plan(), "Change to the intervention")
    return p.digest(LOCK)


class Release:
    """Intervene exactly where the original rule would start its quiet period."""

    def __init__(self, base, raised):
        self.base = base
        self.raised = raised
        self.reset()

    def reset(self):
        self.base.reset()
        self.check = False
        self.start = None
        self.position = None
        self.lift = 0

    @property
    def stage(self):
        # Withhold the public completion signal until the lift is complete.
        return "withdraw" if self.raised and self.check else self.base.stage

    @property
    def block(self):
        return self.base.block

    @property
    def grasp_misses(self):
        return self.base.grasp_misses

    def __call__(self, x, g):
        if self.raised and self.check and self.start is None and dense.ready(x, g, self.base.stage):
            self.start = self.base.i
            self.position = np.array([0.425 + 0.1 * x[12], 0.1 * x[13], HEIGHT])
        if self.start is None:
            command = self.base(x, g)
            self.check = self.base.stage == "observe"
            return command
        # Movement is over. Keep the fingers open and raise the wrist without
        # changing the requested horizontal location. All commands use the
        # frozen model's original servo and count against the episode limit.
        if self.lift < MAX_LIFT and self.check:
            arm = x[:19].astype(np.float32)
            yaw = float(np.arctan2(arm[16], arm[15]))
            self.lift += 1
            a = self.base.control(arm, self.position, yaw, -0.45, 0.76)
            if 0.1 * x[14] >= MIN_HEIGHT or self.lift == MAX_LIFT:
                self.check = False
            return a
        # Objects drifted beyond the original 22 mm stop threshold during the
        # lift. The original decision procedure takes over instead of a grader.
        self.start = None
        self.lift = 0
        self.check = False
        return self(x, g)


def paths(family, block, arm):
    stem = ROOT / arm / f"{family}_{block}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json"), stem.with_suffix(".replay")


def rows(args):
    family, block, arm = args
    file, receipt, _ = paths(*args)
    meta = json.loads(receipt.read_text())
    p.check(
        meta["key"] == list(args)
        and meta["design"] == p.digest(LOCK)
        and meta["data"] == p.digest(file),
        "Different withdrawal arm",
    )
    with np.load(file, allow_pickle=False) as f:
        d = dict(f)
    dense.check_rows(d, 32, family, block, "fiber", "repeat")
    p.check(meta["starts"] == trial.identities(d), "Changed start")
    return d, meta


def paired(a, b):
    """Audit control equality up to the first completion declaration."""
    p.check(trial.identities(a) == trial.identities(b), "Unpaired starts")
    sa = trial.split_arrays(a, "actions", "length")
    sb = trial.split_arrays(b, "actions", "length")
    for i, (x, y) in enumerate(zip(sa, sb, strict=True)):
        prefix = len(x) - int(a["wait"][i])
        np.testing.assert_array_equal(x[:prefix], y[:prefix])
        if not a["wait"][i]:
            np.testing.assert_array_equal(x, y)


def worker(job):
    family, block, recheck = job
    if not hasattr(worker, "env"):
        worker.env = layouts.make(32)
    env = worker.env
    data = []
    nums = []
    for arm in ARMS:
        args = (family, block, arm)
        path, receipt, audit = paths(*args)
        if receipt.exists():
            d, meta = rows(args)
        else:
            p.check(not recheck, "Missing originals")
            policy = Release(trial.build("fiber", 32), arm == "raised")
            d = dense.pack(
                [
                    dense.episode(env, 32, family, block * dense.BATCH + i, "repeat", policy)
                    for i in range(dense.BATCH)
                ]
            )
            dense.check_rows(d, 32, family, block, "fiber", "repeat")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez_compressed(f, **d)
            temp.replace(path)
            meta = dict(
                key=list(args),
                design=p.digest(LOCK),
                data=p.digest(path),
                starts=trial.identities(d),
                weight=policy.base.weight_sha,
            )
            temp.write_text(json.dumps(meta, indent=2) + "\n")
            temp.replace(receipt)
        if recheck and not audit.exists():
            result = dense.replay(env, d, (32, family, block, "fiber", "repeat"))
            result["receipt"] = p.digest(receipt)
            tmp = audit.with_suffix(".writing")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(audit)
        data.append(d)
        nums.extend([int((d["first"] > 0).sum()), int(d["settled"].sum()), int(d["precise"].sum())])
    paired(*data)
    return family, block, *nums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("lock", "run", "replay"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--blocks", type=int, nargs="+", choices=range(10), default=list(range(10)))
    parser.add_argument(
        "--families", nargs="+", choices=layouts.FAMILIES, default=list(layouts.FAMILIES)
    )
    a = parser.parse_args()
    if a.operation == "lock":
        with LOCK.open("x") as f:
            f.write(json.dumps(plan(), indent=2) + "\n")
        print(verify())
        return
    verify()
    jobs = [(f, j, a.operation == "replay") for j in a.blocks for f in a.families]
    p.check(len(set(jobs)) == len(jobs), "Repeated cell")
    start = time.monotonic()
    with multiprocessing.get_context("forkserver").Pool(processes=a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(worker, jobs), 1):
            print(
                f"{i}/{len(jobs)}",
                a.operation,
                *row,
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
