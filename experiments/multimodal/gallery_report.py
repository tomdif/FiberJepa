"""Use the same two full galleries for new predictors and a preregistered reference."""

from __future__ import annotations

import argparse

import numpy as np

from . import audit, caption_scale_lock, contrasts, evidence, flickr_report, spoken_report, tables
from .robot_data import ensure

SIZES = ("voice_micro42", "shared12_s42", "voice_base42", "voice_large42")


def score(names, reference, folder, *, write=False):
    ensure(reference in names and len(names) == len(set(names)) > 1, "Unmatched entry")
    for part in ("dev", "val", "flickr"):
        records, values, rows = {}, {}, []
        speakers = None
        for name in names:
            if part == "flickr":
                meta, raw, speaker = flickr_report.read(name)
                if speakers is not None:
                    ensure(np.array_equal(speakers, speaker), "Different order")
                speakers = speaker
            else:
                meta, raw = spoken_report.read(name, part)
            if values:
                evidence.exact(values[names[0]], raw, spoken_report.ROLES)
            records[name] = meta
            values[name] = raw
            rows.extend(spoken_report.rows_for(name, part, raw))
        pairs = {}
        for n in names:
            if n == reference:
                continue
            print(part, n, "vs", reference, flush=True)
            a, b = values[n], values[reference]
            pairs[n + "_vs_" + reference] = (
                spoken_report.compare(a, b)
                if speakers is None
                else flickr_report.paired(a, b, speakers)
            )
        summary = dict(
            records=records,
            draws=contrasts.DRAWS,
            seed=contrasts.SEED,
            reference=reference,
            paired_pp=pairs,
        )
        tables.setfile(folder / (part + ".json"), summary, write)
        tables.setfile(folder / (part + ".csv"), tables.csv_text(rows), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    audit.start()
    caption_scale_lock.run()
    score(SIZES, caption_scale_lock.REFERENCE, tables.FOLDER / "caption_scale", write=a.write)
