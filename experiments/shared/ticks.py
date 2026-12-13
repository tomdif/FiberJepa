"""Recover the reference decision times and apply them to a ten-command policy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .horizon_report import TASKS
from .transcript import DOCS, check, emit, inventory, read, sha

CLOCKS = DOCS / "interval" / "decisions.json"


def calls(limit):
    check(limit >= 10 and limit % 10 == 0, "Budget")
    return [*range(0, limit, 10), limit - 5]


def audit(raw):
    """Reconstruct lengths from every saved execution-level solve in the public files."""
    release = inventory("solver-simulator") | inventory("solver-fourroom")
    rows = {}
    for task, (_, limit) in TASKS.items():
        sources = {}
        for p in sorted((raw / task).glob("*/seed*.json")):
            f = str(Path("results/references") / p.relative_to(raw))
            check(sha(p.read_bytes()) == release[f]["sha256"], "Reference changed")
            data = read(p)
            cfg = data["config"]
            rule = cfg.get("plan_config", cfg.get("hierarchical_plan_config"))
            width = rule.get("level1", rule)["action_block"]
            horizon = rule["receding_horizon"]
            check(width == 5 and horizon == 2 and cfg["eval"]["eval_budget"] == limit, "Clock")
            check(len(data["rows"]) == 50, "Expected 50 traces")
            for item in data["rows"]:
                blocks = [
                    width * min(horizon, s["horizon"]) for s in item["solves"] if s["level"] == 1
                ]
                check(
                    sum(blocks) == limit and np.cumsum([0, *blocks[:-1]]).tolist() == calls(limit),
                    "Calls",
                )
            sources[f] = 50
        check(len(sources) == (9 if task == "fourroom" else 6), "Incomplete reference grid")
        rows[task] = dict(
            decisions_after=calls(limit), limit=limit, trials=sum(sources.values()), sources=sources
        )
    return rows


class FinalLook:
    """Deliver the stored actions at unused midpoints without reading the image."""

    step = 5

    def __init__(self, ten, budget):
        self.ten = ten
        self.budget = budget
        self.meta = dict(ten.meta, commit=5, decisions_after=calls(budget))

    def recurrent(self, obs, memory):
        ticks = {0 if m is None else m[0] for m in memory}
        check(len(ticks) == 1, "Asynchronous streams")
        t = ticks.pop()
        check(t < self.budget, "End of schedule")
        if t % 10 and t < self.budget - 10:
            return np.stack([m[2] for m in memory]), [(t + 5, m[1], None) for m in memory]
        previous = [m[1] if m else None for m in memory]
        if t >= self.budget - 10:
            # The underlying policy advances by five and preserves its actual RGB memory.
            action, updates = self.ten.actor.recurrent(obs, previous)
            return action[:, :5], [(t + 5, u, None) for u in updates]
        action, updates = self.ten.recurrent(obs, previous)
        return action[:, :5], [
            (t + 5, u, a[5:10].copy()) for u, a in zip(updates, action, strict=True)
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("results/references"))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = audit(args.raw)
    emit(CLOCKS, result, args.write)
    print(sum(v["trials"] for v in result.values()), "traces verified")
