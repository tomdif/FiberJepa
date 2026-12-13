"""Compare partial trust in the motion correction on the same development starts."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
import torch

from experiments.transfer.records import read, require, sha

from . import pilot_report as pilot
from . import trust
from .pilot import COUNT, GROUPS, LEVELS, RESULTS, sample
from .trust_trial import ROOT, TRIALS

OUT = Path("benchmarks/slip/trust")
LEDGER = Path("benchmarks/artifacts/slip-trust.json")
REFERENCE = ("tempo", "visual", "shear")
TAGS = REFERENCE + tuple("trust_" + k for k in TRIALS)
PAIRS = tuple(("trust_" + k, v) for k, (mode, _) in TRIALS.items() for v in (mode, "tempo")) + (
    ("trust_soft", "trust_after"),
    ("trust_visual", "trust_first"),
)


def combine(reference, added):
    rows = {}
    for text, prefix in ((reference, ""), (added, "trust_")):
        reader = csv.reader(io.StringIO(text))
        require(next(reader) == list(pilot.COLS), "Ledger header")
        for row in reader:
            name = prefix + row[3]
            if name not in TAGS:
                continue
            row[3] = name
            key = (int(row[0]), name)
            rows.setdefault(key, []).append(row)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(pilot.COLS)
    for j in range(GROUPS):
        for tag in TAGS:
            writer.writerows(rows[(j, tag)])
    return out.getvalue()


def audit(data, models=None):
    index = read(LEDGER)["files"]
    records = {k: v for k, v in index.items() if k.startswith("results/")}
    checks = {str(trust.TARGET / f"{tag}_0.pt") for tag in trust.MODES}
    require(set(index) == set(records) | checks, "Archive")
    summary = {}
    if models:
        for tag in trust.MODES:
            name = f"{tag}_0.pt"
            p = models / name
            require(sha(p) == index[str(trust.TARGET / name)]["sha256"], "Model hash")
            ck = torch.load(p, map_location="cpu", weights_only=True)
            require(
                ck["mode"] == tag and ck["steps"] == 6000 and ck["code"] == sha(trust.__file__),
                "Model training",
            )
            require(
                ck["model_sha"]
                == read(LEDGER.with_name("slip-fits.json"))["files"][str(trust.OUT / name)][
                    "sha256"
                ],
                "Parent fit",
            )
            require(ck["groups"] == list(trust.LEARN) and ck["seed"] == 0, "Practice split")
            summary[tag] = [ck["count"], ck["curve"][-1]]
        print("Fits", summary)
    if data is not None:
        specs, tasks = sample()
        text = pilot.reconstruct(
            data / "trust", specs, tasks, tuple(TRIALS), LEVELS, (0,), (ROOT, records)
        )
        ref = pilot.reconstruct(
            data / "pilot",
            specs,
            tasks,
            pilot.TAGS,
            LEVELS,
            (0,),
            (RESULTS, read(pilot.LEDGER)["files"]),
        )
        require(ref == (pilot.OUT / "attempts.csv").read_text(), "Pilot outcomes")
        for j in range(GROUPS):
            key = f"level0/pair{j:03d}.npz"
            with (
                np.load(data / "trust" / "after_s0" / key, allow_pickle=False) as q,
                np.load(data / "pilot" / "tempo_s0" / key, allow_pickle=False) as p,
            ):
                for name in ("geometry", "matrix", "goal", "estimated"):
                    require(np.array_equal(q[name], p[name]), "Different inputs")
                require(
                    np.array_equal(q["observation"][:, 0], p["observation"][:, 0]), "Initial view"
                )
    else:
        text = (OUT / "attempts.csv").read_text()
        ref = (pilot.OUT / "attempts.csv").read_text()
    result = pilot.analyze(combine(ref, text), GROUPS, TAGS, LEVELS, (0,), PAIRS)
    result["additional_attempts"] = len(TRIALS) * len(LEVELS) * COUNT * GROUPS
    result["attempts_including_references"] = result.pop("attempts")
    return text, result


def main():
    c = argparse.ArgumentParser()
    c.add_argument("--root", type=Path)
    c.add_argument("--models", type=Path)
    c.add_argument("--write", action="store_true")
    args = c.parse_args()
    text, result = audit(args.root, args.models)
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    file = OUT / "attempts.csv"
    summary = OUT / "summary.json"
    if args.write:
        require(args.models and args.root, "Expected models and replay data")
        OUT.mkdir(exist_ok=True, parents=True)
        file.write_text(text)
        summary.write_text(output)
    require(text == file.read_text() and output == summary.read_text(), "Estimates")
    for k in TAGS:
        print(k, *[s[k]["solved"] for s in result["scores"].values()])


if __name__ == "__main__":
    main()
