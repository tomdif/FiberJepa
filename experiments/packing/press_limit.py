"""Use observed event heights to limit the last step of a simulated press.

The estimator sees no button depths. It reads wrist positions from the optical
fit, predicts an approach to the upper half of that empirical distribution,
then verifies any change from camera evidence after lifting the hand.
"""

from __future__ import annotations

import argparse

import numpy as np

from . import event_fit, kinetic, press
from . import protocol as p

GAIN = 0.82
RATES = {"gentle": 0.75, "brisk": 0.94}
METHODS = {
    k + suffix: (v, linear)
    for k, v in RATES.items()
    for suffix, linear in (("", False), ("_gain", True))
}


class Limited(press.Planner):
    def __init__(self, net, name):
        self.rate, linear = METHODS[name]
        super().__init__(net, "linear" if linear else "carry")
        _, records = event_fit.load("a")
        self.heights = np.quantile(records["arm"][:, 2], [0.75, 0.50, 0.25])
        self.name = name

    def begin(self, votes):
        super().begin(votes)
        self.retries = 0

    def observe(self, sample, pos):
        last = self.active
        prev = self.failed
        super().observe(sample, pos)
        self.retries = self.retries + 1 if last == self.active and prev < self.failed else 0

    def advance(self, arm, snapshot):
        p.check(arm.shape == (19,), "Only arm data")
        pos = arm[12:15].astype(float) * 0.1 + [0.425, 0, 0]
        if self.stage == "observe":
            self.observe(snapshot(), pos)
        m = self.a.pose[self.active]
        point, yaw = m[:3], float(m[3])
        target = point + [0, 0, 0.063]
        speed = 0.94
        if self.stage == "approach" and (
            (np.linalg.norm(pos[:2] - target[:2]) < 0.006 and pos[2] > 0.164 and arm[17] > 2.4)
            or self.elapsed >= 55
        ):
            self.change("press")
        height = self.heights[min(self.retries, 2)]
        if self.stage == "press" and (
            (pos[2] <= height + 0.0015 and self.elapsed >= 2) or self.elapsed >= 10
        ):
            self.change("lift")
        if self.stage == "press":
            # The existing servo applies gain .82. Request the remaining
            # vertical travel, still subject to its ordinary speed limit.
            target = point.copy()
            target[2] = pos[2] + (height - pos[2]) / GAIN
            speed = self.rate
            p.check(abs(kinetic.CAP[2] - 0.184) < 1e-8, "Unexpected units")
        u = self.controller(arm, target, yaw, speed)
        stage = self.stage
        if self.stage == "lift" and (pos[2] >= 0.164 or self.elapsed >= 24):
            self.change("observe")
        self.elapsed += 1
        return np.clip(u, -1, 1).astype(np.float32), press.PHASES.index(stage)


def test(job):
    from unittest.mock import patch

    import torch

    from . import press_motion as diagnostic
    from . import press_study as src

    name, i = job
    torch.set_num_threads(1)
    actor = Limited(press.system() if not METHODS[name][1] else None, name)
    results = []
    with patch.object(src, "driver", return_value=actor):
        for t in range(1, 6):
            row = src.episode(name, 42, t, i, split="development")
            src.reconstruct(name, row)
            for k, v in src.episode(name, 42, t, i, tape=row, split="development").items():
                np.testing.assert_array_equal(v, row[k], err_msg=k)
            d = diagnostic.metrics(row)
            results.append(
                [
                    row["solved"],
                    row["length"],
                    row["count"],
                    row["attempts"],
                    row["rejected"],
                    row["branches"],
                    d["press"],
                    d["contact"],
                    d["saturated"],
                ]
            )
    return name, i, results


def pilot(workers, count):
    import multiprocessing

    jobs = [(name, i) for i in range(count) for name in METHODS]
    result = {k: [] for k in METHODS}
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for name, i, values in pool.imap_unordered(test, jobs):
            result[name].extend(values)
            print(name, i, np.array(values).sum(0).round(4), flush=True)
    for name, values in result.items():
        v = np.array(values)
        print("Overall", name, v[:, :6].sum(0), v[:, 6:].mean(0).round(5))


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--workers", type=int, default=4)
    q.add_argument("--count", type=int, default=4)
    pilot(**vars(q.parse_args()))
