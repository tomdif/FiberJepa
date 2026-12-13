"""Choose one 40-command partition using only the prespecified practice traces."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from fiber.second_chance import TRIALS

from .exploration import trial
from .transcript import FITS, check, emit, inventory, read, sha
from .transfer import PUSH
from .transfer_lock import draws, lock
from .windows import FOLDER

PILOT = FOLDER / "practice.csv"
SCORES = FOLDER / "selection.json"
TOTAL = 6144
HEAD = ("method", "seed", "index", "row", "episode", "start", "first")


def traces(root):
    files = inventory("unified-retries")
    reg, _ = lock()
    reference = draws(PUSH, True)
    data = io.StringIO()
    w = csv.writer(data, lineterminator="\n")
    w.writerow(HEAD)
    audit = {}
    for s in FITS:
        prefix = None
        short = None
        for method, schedule in sorted(TRIALS.items()):
            file = Path(str(s)) / (method + ".json")
            p = root / file
            key = "results/shared/cadence/" + file.as_posix()
            check(sha(p.read_bytes()) == files[key]["sha256"], "File digest")
            trace = read(p)
            cfg = trace["config"]
            who = reg["policies"][str(s)]["unified"].copy()
            del who["retry"]
            who.update(
                model="Unified with shorter retries",
                schedule=dict(blocks=list(schedule.blocks), spread=schedule.spread),
            )
            env = {
                **reg["panels"][PUSH],
                "source": sha((FOLDER.parent / "transfer/practice-distance.csv").read_bytes()),
            }
            check(
                cfg == {**env, "lock": "development", "variant": method, "policy": who},
                "Trial settings",
            )
            rec = trace["records"]
            for r, q in zip(rec, reference, strict=True):
                h = trial(r, 2, 90)
                check(all(r[k] == q[k] for k in ("row", "episode", "start")), "Practice pair")
                w.writerow((method, s, q["index"], q["row"], q["episode"], q["start"], h))
            early = [np.asarray(v["actions"][:50], dtype="<f4").tobytes() for v in rec]
            if prefix is None:
                prefix = early
            check(early == prefix, "Different pre-retry controls")
            if method in ("late_fixed", "late_alternate"):
                later = [np.asarray(v["actions"][:75], dtype="<f4").tobytes() for v in rec]
                if short is None:
                    short = later
                check(later == short, "Different 75-command prefixes")
        audit[str(s)] = dict(through50=sha(b"".join(prefix)), late_through75=sha(b"".join(short)))
    check(len(files) == len(TRIALS) * len(FITS), "Incomplete grid")
    return data.getvalue(), audit


def select(table):
    """Negative counts sort high to low. Shorter mean time wins the next tiebreak."""
    return min(table, key=lambda k: (-table[k]["points"], -table[k]["by90"], table[k]["cost"], k))


def compare(text, prefix):
    source = csv.DictReader(io.StringIO(text))
    check(tuple(source.fieldnames) == HEAD, "Header")
    rows = draws(PUSH, True)
    data = {k: [] for k in sorted(TRIALS)}
    for seed in FITS:
        for name in data:
            for pair in rows:
                r = next(source)
                check(
                    r["method"] == name
                    and int(r["seed"]) == seed
                    and all(int(r[k]) == pair[k] for k in ("index", "row", "episode", "start")),
                    "Input order",
                )
                hit = int(r["first"])
                check(0 <= hit <= 90, "Success")
                data[name].append(hit)
    check(next(source, None) is None and sum(map(len, data.values())) == TOTAL, "Full grid")
    scores = {}
    for name, series in data.items():
        a = np.array(series).reshape(len(FITS), -1)
        ok = a > 0
        by = {f"by{t}": int((ok & (a <= t)).sum()) for t in (25, 50, 70, 75, 90)}
        cost = int(np.where(ok, a, 90).sum())
        scores[name] = dict(
            **by,
            points=by["by75"] + 2 * by["by90"],
            cost=cost,
            mean=round(cost / a.size, 6),
            by_fit=ok.sum(1).tolist(),
        )
    return dict(
        ledger=sha(text.encode()),
        prefix=prefix,
        trials=TOTAL,
        methods=scores,
        selected=select(scores),
    )


def main(raw, write):
    check(raw or not write, "Require all raw actions")
    text, proof = traces(raw) if raw else (PILOT.read_text(), read(SCORES)["prefix"])
    summary = compare(text, proof)
    emit(PILOT, text, write)
    emit(SCORES, summary, write)
    for name, table in summary["methods"].items():
        print(name, table["by75"], table["by90"], table["mean"], table["points"])
    print("Selected", summary["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
