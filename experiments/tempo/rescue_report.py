"""Regrade complete corner trials against the first released Sweep weights and paths."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT, Body
from experiments.transfer.records import read, require

from .corner_panel import FOLDER, TRACES, verify
from .corner_report import first, hits, verify_npz
from .corner_set import CAPS, END, clearance
from .gap_probe import HOT
from .gap_report import LEDGER, audit, paired, table_rows, valid_time
from .pace_report import altered
from .rescue import FOLDER as RESCUE
from .rescue import SELECT, TRIALS
from .statistics import grade

OUT = FOLDER / "rescue"
HEADER = ("policy", "pair", "start", "entry", "hold", "clear", "active", "different_at")
TAGS = ("clear", *TRIALS)


def events(data, body, tasks, ref):
    u, pose = data["actions"], data["pose"]
    require(u.shape == (COUNT, END, 2) and np.abs(u).max() <= 1.0, "Action bounds")
    require(pose.shape == (COUNT, END, 3), "Pose shape")
    override = data["override"]
    require(
        override.dtype == bool
        and override.shape == (COUNT, END)
        and not np.any(override & data["brake"]),
        "Override",
    )
    first_ok, hold = grade(tasks, body, pose)
    require(np.array_equal(first_ok, data["first"]) and np.array_equal(hold, data["hold"]), "Grade")
    for name in ("goal", "matrix", "estimated", "geometry"):
        require(np.array_equal(data[name], ref[name]), "Different input " + name)
    clear = first(clearance(body, pose) >= 30.0)
    diff = altered(ref["actions"], u)
    # A physical position may first diverge with the differing command.
    before = (diff[:, None] < 0) | (np.arange(1, END + 1)[None, :] < diff[:, None])
    for name in ("pose", "pusher", "velocity"):
        require(np.array_equal(data[name][before], ref[name][before]), "Changed prefix " + name)
    return np.stack([first_ok, hold, clear, override.sum(1), diff], -1)


def collect(root, folder=RESCUE, tags=TAGS):
    import csv
    import io

    ledger = read(LEDGER / f"{folder.name}.json")["files"]
    base = read(LEDGER / "tempo-corners.json")["files"]
    settings, cases = verify()
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    seen, known = set(), set()
    for j, pair in enumerate(SELECT):
        ref = verify_npz(root / TRACES.name / "clear_s0" / f"trial{pair:02d}.npz", base, known)
        for tag in tags:
            item = (
                ref
                if tag == "clear"
                else verify_npz(
                    root / folder.name / f"{tag}_s0" / f"trial{j:02d}.npz", ledger, seen
                )
            )
            z = events(item, Body(**settings[pair]["body"]), cases[pair], ref)
            for i, vals in enumerate(z):
                writer.writerow((tag, pair, i, *vals))
    require(seen == set(ledger) and len(known) == len(SELECT), "File coverage")
    return buf.getvalue()


def check(x, ref):
    a, h, c, n, d = np.moveaxis(x, -1, 0)
    require(all(valid_time(v, END).all() for v in (a, h, c, d)), "Event index")
    require(((h == -1) | ((a > 0) & (h >= a + 9))).all(), "Incomplete hold")
    require(((0 <= n) & (n <= END)).all(), "Activity")
    for src, dst in zip(
        np.moveaxis(x[..., :3], -1, 0), np.moveaxis(ref[..., :3], -1, 0), strict=True
    ):
        changed = src != dst
        earlier = np.minimum(np.where(src < 0, END + 1, src), np.where(dst < 0, END + 1, dst))
        require(
            (~changed | ((d > 0) & (d <= earlier))).all(), "Event differs before any command change"
        )


def summarize(records, tags=TAGS):
    import hashlib

    rows = table_rows(records, HEADER, SELECT, tags)
    base = rows["clear"]
    require((base[..., -1] == -1).all(), "Reference change")
    stats = {}
    for tag, data in rows.items():
        check(data, base)
        _, h, c, n, d = np.moveaxis(data, -1, 0)
        stats[tag] = {
            "by": {str(k): paired(hits(h, k), hits(base[..., 1], k)) for k in CAPS},
            "by_group": (h > 0).sum(1).tolist(),
            "clear": (c > 0).sum(1).tolist(),
            "uncleared_misses": int(((h < 0) & (c < 0)).sum()),
            "changed_commands": int((d > 0).sum()),
            "total_active_steps": int(n.sum()),
            "selected_eight": int((h[: len(HOT)] > 0).sum()),
            "other_eight": int((h[len(HOT) :] > 0).sum()),
        }
    return {
        "sha256": hashlib.sha256(records.encode()).hexdigest(),
        "rows": len(tags) * COUNT * len(SELECT),
        "starts": COUNT * len(SELECT),
        "pairs": list(SELECT),
        "arms": stats,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--root", type=Path)
    summary = audit(OUT, cli.parse_args(), collect, summarize)
    for name, arm in summary["arms"].items():
        print(
            name,
            *(s["n"] for s in arm["by"].values()),
            arm["by"]["80"]["wins"],
            arm["by"]["80"]["losses"],
            arm["uncleared_misses"],
        )


if __name__ == "__main__":
    main()
