"""Package synchronized corner recoveries as a local, network-free viewer."""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from pathlib import Path

import numpy as np

from experiments.replication.design import COUNT
from experiments.transfer.design import Body
from experiments.transfer.records import read, require

from .corner_panel import ARMS, FOLDER, TRACES, verify
from .corner_report import first, fits, verify_npz
from .corner_set import END, clearance, suite
from .corner_trial import PILOTS
from .viewer import b64, block, board, pack_track

LABELS = {
    "renew": "Planner alone",
    "early": "Ratchet",
    "clear": "Sweep",
    "ratchet": "Ratchet from 17",
    "sixteen": "Sweep from 17",
}
TARGET = Path("reports/Fiber-JEPA-corners.html")


def package(tasks, body, data):
    frame, bits, events = pack_track(tasks, body, data)
    gap = clearance(body, data["pose"])
    require(gap.shape == (COUNT, END), "Gap shape")
    require(np.isfinite(gap).all() and np.abs(gap).max() < 327, "Gap range")
    require(np.array_equal(events[:, 0], data["first"]), "First entry")
    require(np.array_equal(events[:, 1], data["hold"]), "First hold")
    extra = first(gap >= 30)
    summary = np.column_stack((events, extra, data["override"].sum(1)))
    gap_bytes = np.rint(gap * 100).astype("<i2").tobytes()
    return block(frame, bits) + gap_bytes, summary


def source_rows(pilot):
    table = FOLDER / ("development.csv" if pilot else "test.csv")
    with table.open() as f:
        return {
            (int(r["fit"]), r["policy"], int(r["pair"]), int(r["start"])): [
                int(r[k]) for k in ("entry", "hold", "clear", "override_count")
            ]
            for r in csv.DictReader(f)
            if r["policy"] in ARMS
        }


def panel(root, pilot):
    directory = root / (PILOTS.name if pilot else TRACES.name)
    archive = "tempo-pin" if pilot else "tempo-corners"
    records = read(FOLDER.parents[1] / "artifacts" / f"{archive}.json")["files"]
    expected = source_rows(pilot)
    specs, rows = suite() if pilot else verify()
    used = set()
    panels = []
    for j, (spec, tasks) in enumerate(zip(specs, rows, strict=True)):
        config = board(spec, tasks)
        body = Body(**spec["body"])
        panels.append(dict(board=config, fits=[]))
        for fit in fits(pilot):
            packs, events = [], []
            for tag in ARMS:
                path = directory / f"{tag}_s{fit}" / f"trial{j:02d}.npz"
                data = verify_npz(path, records, used)
                raw, times = package(tasks, body, data)
                require(len(raw) == COUNT * END * 13, "Unexpected packing")
                packs.append(raw)
                for i, record in enumerate(times.tolist()):
                    require(record == expected.pop((fit, tag, j, i)), "Different score")
                events.append(times.tolist())
            packed = b64(zlib.compress(b"".join(packs), 8))
            panels[-1]["fits"].append(dict(seed=fit, records=events, trace=packed))
    require(not expected, "Missing tasks")
    n = len(panels) * len(fits(pilot)) * COUNT
    if not pilot:
        require(set(records) == used, "Unaccounted trials")
    return dict(
        name="Development" if pilot else "Independent",
        n=n,
        panels=panels,
    )


def build(root, out, pilot=False):
    data = dict(arms=list(ARMS), labels=LABELS, groups=[panel(root, True)])
    if not pilot:
        data["groups"].append(panel(root, False))
    text = Path(__file__).with_suffix(".html").read_text()
    require(text.count("@@TRACKS@@") == 1, "Missing placeholder")
    raw = json.dumps(data, allow_nan=False, separators=(",", ":"))
    require("<" not in raw, "Unexpected HTML")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(text.replace("@@TRACKS@@", raw))
    print(out, out.stat().st_size, sum(g["n"] for g in data["groups"]) * len(ARMS), "traces")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results"))
    cli.add_argument("--out", type=Path, default=TARGET)
    cli.add_argument("--pilot", action="store_true")
    build(**vars(cli.parse_args()))
