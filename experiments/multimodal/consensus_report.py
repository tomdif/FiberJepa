"""Compare the three exploratory caption continuations on development data only."""

from __future__ import annotations

import argparse

from . import audit, consolidation_lock, contrasts, spoken_report, tables
from .download import digest
from .robot_data import ensure

DEST = tables.FOLDER / "concepts"


def run(write=False):
    audit.start()
    fits = consolidation_lock.pilots()
    rows = []
    ledgers = {}
    index = {}
    for name, entry in fits.items():
        meta, d = spoken_report.read(name, "dev")
        ensure(meta["model"] == entry["model"], "Model changed")
        ledgers[name] = d
        index[name] = dict(model=entry["model"], log=entry["log"], predictions=meta["sha256"])
        rows.extend(spoken_report.rows_for(name, "dev", d))
    comparisons = {}
    for a, b in (("group", "plain"), ("one", "plain"), ("group", "one"), ("plain", None)):
        left = "concept_" + a
        right = "concept_" + b if b else consolidation_lock.ORIGIN
        comparisons[left + "_vs_" + right] = spoken_report.compare(ledgers[left], ledgers[right])
    summary = dict(
        ledger=index,
        draws=contrasts.DRAWS,
        seed=contrasts.SEED,
        source=digest(consolidation_lock.PILOT_PATH),
        comparisons=comparisons,
    )
    tables.setfile(DEST / "dev.csv", tables.csv_text(rows), write)
    tables.setfile(DEST / "dev.json", summary, write)
    for name in fits:
        print(
            name,
            {
                r["task"]: round(100 * r["r1"], 3)
                for r in rows
                if r["name"] == name and r["subset"] == "all" and r["task"].startswith("predict")
            },
        )
    for k, v in comparisons.items():
        print(k, v["recordings"]["predict_audio_to_rgb"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    run(p.parse_args().write)
