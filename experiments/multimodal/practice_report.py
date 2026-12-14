"""Compare every goal policy with matched starts, including failure and zero-action controls."""

from __future__ import annotations

import argparse

import numpy as np

from . import contrasts, goal_plans, goal_report, practice_lock, practice_run, protocol, tables
from .robot_data import ensure

PRIMARY = practice_lock.PRIMARY + "_cycle"
REFERENCE = protocol.PRIMARY + "_cycle"


def split_records(split):
    evidence = {}
    identities = {}
    for name in practice_run.NAMES:
        sha = tables.identity(name)
        identities[name] = sha
        extra = practice_run.extra(name)
        for rule in goal_plans.METHODS:
            key = f"{name}_{rule}"
            evidence[key] = {}
            for task in goal_report.TASKS:
                record = goal_report.evidence(name, split, task, rule, sha, extra=extra)
                if name != protocol.PRIMARY and rule == "hold":
                    ensure(
                        record["first"] == evidence[protocol.PRIMARY + "_hold"][task]["first"],
                        "Different zero control",
                    )
                evidence[key][task] = record
    return evidence, identities


def head_to_head(records, draws=contrasts.DRAWS):
    """Score all decisions. Separately count how many require movement beyond a zero command."""
    totals, comparisons = goal_report.summarize(records, PRIMARY, draws=draws)
    extras = {}
    tasks = goal_report.TASKS

    def times(key):
        return np.concatenate([records[key][task]["first"] for task in tasks])

    zero = times(protocol.PRIMARY + "_hold")
    for k in records:
        t = times(k)
        extras[k] = dict(
            beyond_hold=int(((t > 0) & (zero == 0)).sum()),
            lost_hold=int(((t == 0) & (zero > 0)).sum()),
            restricted_mean_commands=float(np.where(t == 0, 50, t).mean()),
        )
    return dict(totals=totals, primary_minus_other_pp=comparisons, pooled_diagnostics=extras)


def study(write=False):
    practice_lock.run()
    for split in ("dev", "test"):
        records, identities = split_records(split)
        summary = head_to_head(records)
        result = dict(
            weights=identities,
            primary=PRIMARY,
            reference=REFERENCE,
            draws=contrasts.DRAWS,
            seed=contrasts.SEED,
            **summary,
            records=records,
        )
        tables.setfile(goal_report.DEST / ("practice_" + split + ".json"), result, write)
        print(split, PRIMARY, summary["totals"]["pooled"][PRIMARY])
        for name in (
            REFERENCE,
            "practice_replay_cycle",
            "practice_cue_cycle",
            "practice_short_cycle",
            "practice_slots_inverse",
            "practice_slots_constant",
        ):
            print(
                name,
                summary["primary_minus_other_pp"]["pooled"][PRIMARY + "_vs_" + name + "_by_50"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    study(p.parse_args().write)
