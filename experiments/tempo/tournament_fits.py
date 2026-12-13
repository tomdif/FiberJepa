"""Audit seven study checkpoints and their archived diagnostic curves."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.transfer.records import read, require, sha, write

from .rally import OFFSETS
from .rally import restore as proposal
from .rally_fit import MODES as PROPOSALS
from .selection_fit import MODES as SELECTORS
from .survivors import read as selector
from .tournament import FILES, GROUPS, TRAIN
from .tournament_audit import MANIFEST, RESULT

WEIGHTS = MANIFEST.with_name("tempo-tournament-fits.json")
CURVES = RESULT.with_name("fits.json")
SOURCE = "data/tempo/tournament/practice.json"


def collect():
    practice = read(MANIFEST)["files"][SOURCE]["sha256"]
    index = read(WEIGHTS)["files"]
    result = {}
    used = set()
    for folder, modes, load in (("rally", PROPOSALS, proposal), ("survivors", SELECTORS, selector)):
        for tag in modes:
            file = Path("models") / folder / f"{tag}_0.pt"
            digest = sha(file)
            require(digest == index[str(file)]["sha256"], str(file))
            used.add(str(file))
            net = load(tag, 0, "cpu")
            n = sum(p.numel() for p in net.parameters())
            require(
                all(torch.isfinite(t).all() for t in net.state_dict().values()), "Nonfinite tensor"
            )
            rec = torch.load(file, map_location="cpu", weights_only=True)
            meta = rec["metadata"]
            require(rec["steps"] == 12000 and rec["step"] == 12000, "Schedule")
            item = dict(
                source=practice,
                sha256=digest,
                parameters=n,
                batch=rec["batch"],
                learning_rate=rec["max_lr"],
                history=rec["history"],
            )
            if folder == "rally":
                require(
                    meta["source"] == practice and meta["times"] == list(OFFSETS), "Forecast labels"
                )
                require(meta["teacher"] == sha(Path("models") / FILES[1]), "Different warm start")
                require(meta["groups"] == GROUPS and meta["train"] == TRAIN, "Training partition")
                require((rec["coefficient"], rec["tags"]) == modes[tag], "Control")
                item.update(data=meta, coefficient=rec["coefficient"], tags=rec["tags"])
            else:
                require(meta["index"] == practice, "Training files")
                torch.testing.assert_close(
                    torch.tensor(rec["weights"]), torch.tensor([1.0, 0.55, *modes[tag]])
                )
                item.update(weights=rec["weights"])
            result[tag] = item
    require(used == set(index), "Extra checkpoints")
    return result


def audit(records):
    ref = read(RESULT)
    practice = read(MANIFEST)["files"][SOURCE]["sha256"]
    index = read(WEIGHTS)["files"]
    require(set(records) == set(PROPOSALS) | set(SELECTORS), "Incomplete ablations")
    for tag, row in records.items():
        action = tag in PROPOSALS
        folder = "rally" if action else "survivors"
        key = f"models/{folder}/{tag}_0.pt"
        require(row["sha256"] == index[key]["sha256"] and row["source"] == practice, "Digests")
        history = row["history"]
        require([q["step"] for q in history] == [1, *range(1000, 12001, 1000)], "Time grid")
        require(row["parameters"] == (762044 if action else 510990), "Parameter count")
        if action:
            for name in ("training", "validation"):
                require(row["data"][name + "_counts"] == ref[name]["all"]["counts"], "Entry counts")
        for point in history:
            for item in ("train", "validation"):
                t = torch.tensor(point[item])
                require(
                    len(t) == (3 if action else 4) and t.isfinite().all() and (t >= 0).all(),
                    "Objective",
                )
            if action:
                continue
            v = point["openings"]
            require(v["resets"] == ref["validation"]["all"]["starts"], "Start count")
            for mark in ("first_four", "all_eight"):
                target = ref["validation"]["all"][mark]
                require(
                    v[mark]["possible"] == target["possible"]
                    and v[mark]["unanimous"] == target["reliable"],
                    "Feasible set",
                )
                require(
                    target["reliable"] <= v[mark]["chosen"] <= target["possible"], "Chosen count"
                )
        v = history[-1]
        hits = [] if action else [v["openings"][s]["chosen"] for s in ("first_four", "all_eight")]
        print(tag, [round(a, 5) for a in v["validation"]], *hits)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.weights or args.write:
        result = collect()
        audit(result)
        if args.write:
            write(CURVES, result)
        require(read(CURVES) == result, "Changed training records")
    else:
        audit(read(CURVES))
