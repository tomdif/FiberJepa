"""Separate diagnostic for source episodes used in earlier Cube studies.

Run without --results before scoring. Never delete an entry from the
registered comparison. The optional sensitivity table requires its full
verified ledger and all planned simulator replays.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .sampling import DIR, draws
from .transcript import check, emit, read, sha

OLD = Path("benchmarks/hjepa")
LENGTH = 201


def prior():
    s = read(OLD / "stride/panels.json")
    refs = read(OLD / "split_h_cube.json")["outcomes"]
    output = {}
    for panel, entries in s.items():
        for j, r in enumerate(entries):
            episode, start = r["episode"], r["start"]
            if panel == "public":
                current = refs[j]["matches"]
                # Public labels enumerate the final 200 stored episodes.
                check(current[0]["episode"] == episode + 9800, "Public archive base")
                episode = current[0]["episode"]
                matches = {
                    (m["episode"], m["match"] - m["anchor"] - m["episode"] * LENGTH)
                    for m in current
                }
                check(len(current) == 3 and matches == {(episode, start)}, "Archive identification")
            check(episode not in output and 0 <= start <= LENGTH - 21, "Duplicate earlier source")
            output[episode] = (panel, j, start)
    check(len(output) == 40 + 100 + 50, "Coverage")
    return output


def inspect(table):
    baseline = prior()
    found = []
    for p in ("reserve_cube", "lifting"):
        for r in table[p]:
            ep, j = r["episode"], r["start"]
            check(ep * LENGTH + j == r["row"], "Source row")
            if ep not in baseline:
                continue
            key, index, start = baseline[ep]
            share = max(0, min(start + 20, j + 25) - max(start, j) + 1)
            found.append(
                dict(
                    panel=p,
                    index=r["index"],
                    group=r["group"],
                    episode=ep,
                    start=j,
                    earlier=key,
                    previous_index=index,
                    previous_start=start,
                    shared_frames=share,
                )
            )
    return dict(
        earlier_episodes=len(baseline),
        same_start=sum(e["previous_start"] == e["start"] for e in found),
        intersecting=sum(e["shared_frames"] > 0 for e in found),
        matched=found,
    )


def sensitivity(table, exposure):
    from .challenge import TOTAL, lock
    from .confirm_report import CSV, RESULT, decode, paired, record

    text = CSV.read_text()
    results = read(RESULT)
    check(
        results["evidence"]["replayed"] == TOTAL
        and results["lock"] == lock()[1]
        and results["ledger"] == sha(text.encode()),
        "Full replay required",
    )
    data = decode(text, table)["lifting"]
    seen = {r["episode"] for r in exposure["matched"]}
    mask = np.array([r["episode"] not in seen for r in table["lifting"]])
    strata = np.array([r["group"] for r in table["lifting"]])
    out = {}
    for key, keep in (
        ("new", mask),
        ("previous", ~mask),
        ("random", mask & (strata == "random")),
        ("lift", mask & (strata == "lift")),
    ):
        subset = {k: a[keep] for k, a in data.items()}
        out[key] = dict(
            episodes=int(keep.sum()),
            outcomes={k: record(a) for k, a in subset.items()},
            vs_shared={k: paired(subset["shared"], a) for k, a in subset.items() if k != "shared"},
        )
        print(key, keep.sum(), {k: v["solved"] for k, v in out[key]["outcomes"].items()})
    return dict(ledger=results["ledger"], strata=out)


def main(write, results):
    table = draws()
    info = inspect(table)
    emit(DIR / "cube-history.json", info, write and not results)
    print(
        "Earlier sources",
        info["earlier_episodes"],
        "shared",
        len(info["matched"]),
        "overlapping windows",
        info["intersecting"],
        "same start",
        info["same_start"],
    )
    if results:
        emit(DIR / "cube-sensitivity.json", sensitivity(table, info), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--results", action="store_true")
    main(**vars(parser.parse_args()))
