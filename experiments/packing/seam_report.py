"""Verify matched starts, optical replay, trial contrasts and the contact anomaly."""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from . import analysis as stats
from . import cameras, reference, seam_contact, trial
from . import protocol as p
from . import seam_study as src
from . import visual_report as audit
from . import visual_study as raw


def validate_contact():
    file = reference.DIR / "seam_contact.json"
    x = json.loads(file.read_text())
    g, t, i = seam_contact.KEY
    p.check(
        x["key"] == [g, t, i]
        and x["pair"] == list(seam_contact.PAIR)
        and set(x["arms"]) == set(src.ARMS),
        "Trace",
    )
    for m, z in x["arms"].items():
        d = raw.unpack(src.read(m, g, t))[i]
        p.check(
            z["record"] == p.key(d["actions"]) and not d["solved"] and int(d["seed"]) == z["seed"],
            "Wrong miss",
        )
        np.testing.assert_allclose(
            z["history_mm"][-1],
            d["actual"][1, list(seam_contact.PAIR)] * 100 + [425, 0, 0],
            atol=1e-5,
            rtol=0,
        )
        for hit in z["hits"]:
            coords = [np.asarray(hit[k]) for k in ("xyz", "rotation", "half")]
            np.testing.assert_allclose(
                coords[1].transpose(0, 2, 1) @ coords[1],
                np.broadcast_to(np.eye(3), (2, 3, 3)),
                atol=1e-9,
            )
            np.testing.assert_allclose(
                seam_contact.separation(*coords) * 1000, hit["gap_mm"], atol=1e-9
            )
    return p.digest(file)


def report(write=False):
    table = {m: [] for m in src.ARMS}
    errors = {m: [] for m in src.ARMS}
    info = dict(
        lock=src.verify(),
        draws=stats.DRAWS,
        seed=stats.SEED,
        contact=validate_contact(),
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
                    arow, v = audit.record(8, m, g, t, i, row, start, targets=row["sites"])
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
    with (reference.DIR / "cameras8.csv").open() as f:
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
    out = reference.DIR / "seams_results"
    stats.save(out.with_suffix(".csv"), stats.csv_text(sum(table.values(), [])), write)
    info["trials"] = p.digest(out.with_suffix(".csv"))
    stats.save(out.with_suffix(".json"), info, write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--write", action="store_true")
    report(q.parse_args().write)
