"""Check every ten-command practice trace before selecting one timing rule."""

import argparse
from pathlib import Path

from fiber.spans import OPTIONS

from .choose_interval import metadata
from .placement import PANELS
from .placement_report import compare, extract
from .spans import OUT, config
from .transcript import check, emit
from .turn_return import FOLDER

LEDGER = FOLDER / "spans.csv"
SUMMARY = FOLDER / "spans.json"


def expected(reg, p, digest, s, k, setting):
    who = metadata(reg["policies"][str(s)], "rolling")
    clock = [h for n in setting.stages for h in (n, max(n - 1, 1))]
    who["rule"]["horizons"] = clock
    who["extension"]["schedule"] = clock
    who["phases"] = list(setting.stages)
    return config(who, p, k, digest)


def main(raw, write):
    check(raw or not write, "Use all traces")
    text = (
        extract(raw, settings=OPTIONS, bundle="unified-spans", base=OUT, expected=expected)
        if raw
        else LEDGER.read_text()
    )
    summary = compare(text, OPTIONS, "rolling")
    emit(LEDGER, text, write)
    emit(SUMMARY, summary, write)
    for k, item in summary["methods"].items():
        print(k, [item[p]["solved"] for p in PANELS], item["points"], item["cost"])
    print("Selected", summary["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
