"""Score a single attempt and bounded recovery schedules on the rescue panel."""

from __future__ import annotations

from functools import partial

from experiments.transfer.records import require

from .gap_report import audit, hits, paired, params, table_rows
from .reclaim import FOLDER, TRIALS
from .rescue_report import HEADER, OUT, SELECT, TAGS, collect, summarize

NAMES = ("clear", *TRIALS)


def compare(records):
    results = summarize(records, NAMES)
    reference = table_rows((OUT / "cases.csv").read_text(), HEADER, SELECT, TAGS)
    candidate = table_rows(records, HEADER, SELECT, NAMES)
    require((reference["clear"] == candidate["clear"]).all(), "Sweep anchor")
    for key, data in candidate.items():
        h = data[..., 1]
        comp = {}
        for prev in ("mix", "lever"):
            held = reference[prev][..., 1]
            comp[prev] = {
                k: paired(hits(h, int(k)), hits(held, int(k))) for k in results["arms"][key]["by"]
            }
        results["arms"][key]["against"] = comp
    return results


if __name__ == "__main__":
    summary = audit(
        OUT.parent / "reclaim",
        params(__doc__),
        partial(collect, folder=FOLDER, tags=NAMES),
        compare,
    )
    for name, arm in summary["arms"].items():
        print(name, *(s["n"] for s in arm["by"].values()), arm["against"]["mix"]["80"])
