"""Recreate 12-cube image-goal failures and apply the filter before perception."""

from __future__ import annotations

import argparse
import csv
import multiprocessing
from unittest.mock import patch

import cv2
import numpy as np

from . import analysis, reference, visual
from . import protocol as p
from . import visual_study as src
from .seam_pilot import Filter


def run(row):
    cv2.setNumThreads(1)
    g, t, i = (int(row[k]) for k in ("group", "task", "index"))
    env, cam = src.fixture(12)
    key = (row["method"], 12, g, t, i)
    entry = dict(view=key[0], group=g, task=t, index=i, reset=int(row["reset"]), start=row["start"])
    for kind, cls in (("before", visual.Visual), ("after", Filter)):
        with patch.object(visual, "Visual", cls), patch.object(src, "snapshot", return_value=None):
            d = src.episode(env, cam, *key)
        p.check(
            int(d["seed"]) == entry["reset"] and p.key(d["initial"], d["goal"]) == row["start"],
            "Start mismatch",
        )
        playback = src.episode(env, cam, *key, d)
        for k in d:
            np.testing.assert_array_equal(d[k], playback[k], err_msg=k)
        src.reconstruct(12, d)
        picked = d["selected"]
        err = (
            np.linalg.norm(d["estimates"][:, :, :3] - (d["actual"] * 0.1 + visual.ORIGIN), axis=-1)
            * 1000
        )
        values = dict(
            solved=int(d["solved"]),
            commands=int(d["length"]),
            misses=int(d["misses"]),
            goal_mm=round(
                float(np.max(np.linalg.norm(d["issued_goal"] - d["goal"], axis=1)) * 100), 5
            ),
            selected_mm=round(float(err[np.arange(len(picked)), picked].max()), 5),
            images=p.key(d["target_rgb"], d["rgb"]),
            actions=p.key(d["actions"]),
        )
        entry.update({kind + "_" + k: v for k, v in values.items()})
    cam.close()
    env.close()
    src.fixture.cache_clear()
    return entry


def run_all(workers, write):
    src.verify()
    with (reference.DIR / "cameras12.csv").open() as f:
        failures = [
            r
            for r in csv.DictReader(f)
            if not int(r["solved"]) and r["method"] in ("pictures", "two")
        ]
    p.check(len(failures) == 10, "Check results first")
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        rows = []
        for row in pool.imap(run, failures):
            rows.append(row)
            print(
                row["view"],
                row["group"],
                row["task"],
                row["index"],
                row["before_solved"],
                row["after_solved"],
                row["after_commands"],
                flush=True,
            )
    analysis.save(reference.DIR / "seam_twelve.csv", analysis.csv_text(rows), write)


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__)
    q.add_argument("--workers", type=int, default=1)
    q.add_argument("--write", action="store_true")
    a = q.parse_args()
    run_all(a.workers, a.write)
