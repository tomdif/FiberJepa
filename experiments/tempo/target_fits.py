"""Validate the event proposal and contact correction histories independently of feedback scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.transfer.records import read, require, sha, write

from . import knots, swivel
from .tournament import BATCH, FILES, GROUPS, TRAIN, H

ROOT = Path("benchmarks/tempo")
ART = ROOT.parent / "artifacts"
PRACTICE = "data/tempo/tournament/practice.json"
SETS = {"swivel": swivel.TAGS, "knots": knots.MODES}


def collect(kind):
    result = {}
    for tag in SETS[kind]:
        f = Path("models") / kind / f"{tag}_0.pt"
        net = (swivel if kind == "swivel" else knots).restore(tag, "cpu")
        require(all(t.isfinite().all() for t in net.state_dict().values()), "Nonfinite tensor")
        count = sum(p.numel() for p in net.parameters())
        record = torch.load(f, map_location="cpu", weights_only=True)
        record.pop("model")
        result[tag] = dict(**record, sha256=sha(f), parameters=count)
    return result


def vector(values, length):
    v = torch.tensor(values)
    require(v.shape == (length,) and v.isfinite().all() and (v >= 0).all(), "Error measurements")


def forecast(record):
    require(set(record) == {"1", "3", "6", "9"}, "Forecast steps")
    count = 0
    for k in ("1", "3", "6", "9"):
        row = record[k]
        require(row["all"]["n"] == 4 * (GROUPS - TRAIN) * BATCH, "Validation split")
        require(count <= row["motion"]["n"] <= row["all"]["n"], "Moving counts")
        count = row["motion"]["n"]
        for sub in ("all", "motion"):
            for key in ("mean", "median"):
                vector(row[sub][key], 4)


def verify(kind, table, archive=True):
    index = read(ART / f"tempo-{kind}.json")["files"] if archive else None
    refs = read(ART / "tempo-models.json")["files"]
    practice = read(ART / "tempo-tournament.json")["files"][PRACTICE]["sha256"]
    require(set(table) == set(SETS[kind]), "Incomplete ablations")
    reference = next(iter(table.values()))
    if archive:
        require(
            {k for k in index if k.startswith("models/")}
            == {f"models/{kind}/{tag}_0.pt" for tag in table},
            "Weight set",
        )
    for tag, rec in table.items():
        if archive:
            require(index[f"models/{kind}/{tag}_0.pt"]["sha256"] == rec["sha256"], "Weights")
        require(rec["seed"] == 0 and rec["tag"] == tag and rec["batch"] == 1536, "Run settings")
        meta = rec["metadata"]
        require(
            meta == reference["metadata"]
            and meta["groups"] == GROUPS
            and meta["train"] == TRAIN
            and meta["source"] == practice,
            "Practice source",
        )
        encoder = refs["models/" + FILES[0]]["sha256"]
        history = rec["history"]
        steps = [v["step"] for v in history]
        require(rec["steps"] == steps[-1], "Final step")
        if kind == "swivel":
            require(
                rec["parameters"] == 63205
                and rec["step"] == 8999
                and steps == list(range(500, 9001, 500)),
                "Swivel schedule",
            )
            require(
                meta["teacher"] == encoder and (rec["pivot"], rec["match"]) == swivel.TAGS[tag],
                "Forecast objective",
            )
            require(rec["base"] == reference["base"], "Baseline mismatch")
            forecast(rec["base"])
            for point in history:
                step = point["step"]
                require(
                    point["horizon"] == (1 if step <= 3000 else 3 if step <= 6000 else 5),
                    "Curriculum",
                )
                vector(point["train"], 6)
                require(("validation" in point) == (step % 3000 == 0), "Validation grid")
                if "validation" in point:
                    forecast(point["validation"])
                    for k, part in point["validation"].items():
                        require(
                            part["motion"]["n"] == rec["base"][k]["motion"]["n"],
                            "Different motion subset",
                        )
            print(
                tag, [round(v["motion"]["mean"][2], 4) for v in history[-1]["validation"].values()]
            )
        else:
            require(
                rec["parameters"] == 773340
                and rec["step"] == 12000
                and steps == [1, *range(1000, 12001, 1000)],
                "Knot schedule",
            )
            require(
                meta["encoder"] == encoder
                and meta["teacher"] == refs["models/" + FILES[1]]["sha256"]
                and tuple(rec["mode"]) == knots.MODES[tag],
                "Event objective",
            )
            for split in ("training", "validation"):
                item = meta[split]
                hist = torch.tensor(item["offsets"])
                require(
                    hist.shape == (3, H + 1) and (hist >= 0).all() and (hist[:, 0] == 0).all(),
                    "Event offsets",
                )
                require((hist.sum(-1) == item["rows"]).all(), "Event coverage")
                cumulative = hist.cumsum(-1)
                require((cumulative[:-1] >= cumulative[1:]).all(), "Event order")
            for point in history:
                for key in ("train", "validation"):
                    vector(point[key], 5)
            print(tag, [round(v, 5) for v in history[-1]["validation"]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=tuple(SETS))
    cli.add_argument("--weights", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    file = ROOT / args.kind / "fits.json"
    data = collect(args.kind) if args.weights else read(file)
    verify(args.kind, data)
    if args.out:
        require(args.weights, "Regenerate from the actual checkpoints")
        write(args.out, data)
    else:
        require(read(file) == data, "Fit record changed")
