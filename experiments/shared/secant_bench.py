"""Check whether reusing forecast differences improves short and long control."""

from __future__ import annotations

import sys
from dataclasses import asdict
from functools import lru_cache

from fiber import secants

from . import loop_bench, search_practice
from .transcript import check, read, sha

EXPERIMENT = "secants"
TRIALS = secants.TRIALS


@lru_cache
def choice():
    file = loop_bench.HOME / "practice.csv"
    raw = file.read_text()
    original = read(loop_bench.HOME / "practice.json")
    prior = search_practice.report(loop_bench, raw)
    check(original == prior and sha(raw.encode()) == prior["ledger"], "Training comparison")
    check(not any(prior["repeated"].values()), "Control first-hit drift")
    return prior["selected"]


def make_agent(k, s, step):
    who = loop_bench.make_agent(choice(), s, step)
    return secants.install(who, k)


def policy_spec(prior, k, s, step):
    base = loop_bench.policy_spec(prior, choice(), s, step)
    if (spec := TRIALS[k]) is not None:
        base[secants.KEY] = asdict(spec)
    return base


def baseline():
    tab, _ = search_practice.decode(loop_bench, (loop_bench.HOME / "practice.csv").read_text())
    return {key: cell[choice()] for key, cell in tab.items()}


if __name__ == "__main__":
    search_practice.main(sys.modules[__name__])
