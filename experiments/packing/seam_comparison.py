"""Verify matched starts, optical replay and trial contrasts for the larger-count replications."""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from . import analysis as stats
from . import cameras, reference, seam_counts, trial
from . import protocol as p
from . import seam_study as src
from . import visual_report as audit
from . import visual_study as raw


def run(n, lock, write):
    table = {m: [] for m in src.ARMS}
    errors = {m: [] for m in src.ARMS}
    info = dict(
        lock=lock,
        draws=stats.DRAWS,
        seed=stats.SEED,
        models={},
        comparisons={},
        replays={m: [] for m in src.ARMS},
        reconstructed={m: [] for m in src.ARMS},
    )
    fill = raw.hashes(np.zeros((4, cameras.SIDE, cameras.SIDE, 3), np.uint8))[1::2]
    for t in range(1, 6):
        for g in p.GROUPS:
            first = {}
            for m in src.ARMS:
                d = src.read(m, g, t)
                _, h, a, r = src.paths(m, g, t)
                p.check(json.loads(a.read_text()) == src.replay_stamp(d, h), "Replay")
                info["replays"][m].append(p.digest(a))
                if g == p.GROUPS[0]:
                    p.check(json.loads(r.read_text()) == src.proof(d, h), "Proposals")
                    info["reconstructed"][m].append(p.digest(r))
                if m.endswith("2"):
                    for col in ("target_rgb", "rgb"):
                        x = d[col][:, 1::2]
                        np.testing.assert_array_equal(x, np.broadcast_to(fill, x.shape))
                for i, (row, start) in enumerate(
                    zip(raw.unpack(d), trial.identities(d), strict=True)
                ):
                    arow, v = audit.record(n, m, g, t, i, row, start, targets=row["sites"])
                    table[m].append(arow)
                    errors[m].append(v)
                    images = np.stack([row["target_rgb"], row["rgb"][0]])
                    if m == "raw2":
                        first[i] = (images, row["sites"])
                    elif m == "raw4":
                        np.testing.assert_array_equal(first[i][0][:, ::2], images[:, ::2])
                        np.testing.assert_array_equal(first[i][1], row["sites"])
                        first[i] = (images, row["sites"])
                    else:
                        np.testing.assert_array_equal(first[i][0], images)
                        np.testing.assert_array_equal(first[i][1], row["sites"])
    with (reference.DIR / f"cameras{n}.csv").open() as f:
        old = {r["start"] for r in csv.DictReader(f)}
    for m, rows in table.items():
        starts = {r["start"] for r in rows}
        p.check(
            len(starts) == len(rows) == 400
            and not starts.intersection(old)
            and len(set(info["replays"][m])) == 40
            and len(set(info["reconstructed"][m])) == 5,
            "Coverage",
        )
        info["models"][m] = dict(
            all=audit.scores(rows, errors[m]),
            by_task=[
                audit.scores(rows[i : i + 80], errors[m][i : i + 80]) for i in range(0, 400, 80)
            ],
        )
        counts = info["models"][m]["all"]
        print(m, *(counts[k] for k in ("solved", "commands", "half", "scans", "misses")))
    for a, b in (("clean2", "raw2"), ("clean4", "raw4"), ("clean2", "clean4"), ("raw2", "raw4")):
        delta = audit.compare(table[a], table[b])
        delta["only_first"] = delta.pop("only_pictures")
        delta["only_second"] = delta.pop("only_control")
        info["comparisons"][a + "_minus_" + b] = delta
    info["primary"] = info["comparisons"]["clean2_minus_raw2"]["success_points"]
    print(info["primary"])
    out = reference.DIR / f"seams{n}_results"
    stats.save(out.with_suffix(".csv"), stats.csv_text(sum(table.values(), [])), write)
    info["trials"] = p.digest(out.with_suffix(".csv"))
    stats.save(out.with_suffix(".json"), info, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    q.add_argument("sizes", nargs="+", type=int, choices=seam_counts.SIZES)
    args = q.parse_args()
    lock = seam_counts.verify()
    for n in args.sizes:
        with seam_counts.settings(n):
            run(n, lock, args.write)
