"""Audit the full small-tracker development record, including failed variants.

Use --raw results/shared to reconstruct every compact record from the
published actions. With no arguments only committed files are needed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .series import reference
from .transcript import DOCS, ROOT, check, counts, emit, inventory, packet, read, sha

NAME = "shared-discovery"
PRIMARY = "tracker_shared_full_0_local"
COMPARISON = "tracker_shared_full_0_velocity"
SPLITS = {
    "strain": ("ordinary", "difficult"),
    "arrangements": ("translate", "rotate", "return", "avoid"),
}
PANELS = {"development": 76, "extension": 42, "arrangements": 43, "strain": 27}


def parts(rel):
    if rel.parts[0] == "arrangements":
        _, dev, stem, file = rel.parts
        check(dev == "practice", "Not for the new cases")
        return stem, Path(file).stem, "pusht", False
    if rel.parts[0] == "strain":
        return rel.parts[1], rel.stem, "reacher", False
    _, stem, label, history, file = rel.parts
    check(history in ("cold", "past"), "Invalid split")
    return stem, label, Path(file).stem, history == "past"


def model(files, stem):
    if stem == "e5":
        return read(DOCS / "peer.json")["policies"]["pusht"]["0"]["ckpt"]
    return files[f"models/shared/{stem}.pt"]["sha256"]


def fixed(raw, files, stems=("shared_full_0", PRIMARY, COMPARISON)):
    def get(stem, name):
        p = Path("routes") / stem / (name + ".npz")
        data = (raw / p).read_bytes()
        check(sha(data) == files[str(ROOT / p)]["sha256"], "Route data")
        with np.load(io.BytesIO(data), allow_pickle=False) as f:
            a = dict(f)
        check(a["ckpt"].tobytes().hex() == model(files, stem), "Route weights")
        return a, sha(data)

    a, key = get(stems[0], "paths")
    check(a["rows"].tolist() == [int(i[0]) for i in reference()["pusht"]], "Route order")
    u = a["bank"]
    check(u.shape == (64, 41, 25, 5) and np.max(np.abs(u)) <= 1.000001, "Bank")
    total = u.sum(-2)
    delta = float(np.max(abs(total - total[:, :1])))
    check(delta < 3e-5, "Control sum")
    first = a["first"]
    check(first.shape == (64, 41) and first.min() >= 0 and first.max() <= 25, "Deadline")

    def choice(q):
        check(q.shape == first.shape and np.isfinite(q).all(), "Scores")
        return q.argmin(1)

    which = {"initial": np.zeros(64, int), "original": choice(a["scores"])}
    for stem in stems[1:]:
        data, _ = get(stem, "rank")
        check(data["source"].tobytes().hex() == key, "Different banks")
        for score in ("score", "effect"):
            which[f"{stem}/{score}"] = choice(data[score])
    return dict(
        source=key,
        max_sum_error=delta,
        any_success=int((first > 0).any(1).sum()),
        rows=a["rows"].tolist(),
        first=first.tolist(),
        chosen={k: v.tolist() for k, v in which.items()},
        solved={k: int((first[np.arange(64), v] > 0).sum()) for k, v in which.items()},
    )


def extract(raw, source):
    records = {}
    for key in sorted(inventory(NAME)):
        if not key.endswith(".json"):
            continue
        rel = Path(key).relative_to(ROOT)
        stem, _, _, _ = parts(rel)
        conf, rows = packet(rel, source, raw, bound=stem != "e5")
        records[str(rel)] = dict(config=conf, rows=[list(r) for r in rows])
    return records


def audit(records, source):
    keys = {str(Path(p).relative_to(ROOT)) for p in inventory(NAME) if p.endswith(".json")}
    check(keys == records.keys(), "Incomplete release")
    check(Counter(p.split("/")[0] for p in records) == PANELS, "Number of runs")
    refs = {("development", k): [list(map(int, t)) for t in v] for k, v in reference().items()}
    ref = sha((DOCS / "arrangements/practice.jsonl").read_bytes())
    refs[("arrangements", "pusht")] = [[26 * j, j, 0] for j in range(256)]
    rows = []
    for key, data in sorted(records.items()):
        rel = Path(key)
        panel = rel.parts[0]
        stem, label, task, past = parts(rel)
        cfg = data["config"]
        p = cfg["policy"]
        check(
            p["seed"] == 0 and p["ckpt"] == model(source, stem) and p["commit"] == 5,
            "Weights or feedback",
        )
        check((task, label, past) == (cfg["task"], cfg["variant"], cfg["history"]), "Path")
        if panel == "arrangements":
            check(cfg["input_sha256"] == ref and cfg["panel"] == "practice", "Practice only")
        n = 64 if panel == "development" else 256
        table = data["rows"]
        check(
            n == len(table) == cfg["n"]
            and cfg["budget"] == 50
            and cfg["offset"] == 25
            and not cfg["smoke"],
            "Protocol",
        )
        ids = [x[:3] for x in table]
        check(
            len(set(x[1] for x in ids)) == n and refs.setdefault((panel, task), ids) == ids,
            "Draw mismatch",
        )
        first = np.array([x[3] for x in table])
        check(np.issubdtype(first.dtype, np.integer), "Command count")

        def add(group, a):
            v = counts(a)
            rows.append(
                [
                    panel,
                    task,
                    "past" if past else "cold",
                    stem,
                    label,
                    group,
                    len(a),
                    v["solved"],
                    *v["by"].values(),
                    f"{v['capped']:.6f}",
                ]
            )

        add("all", first)
        if panel in SPLITS:
            groups = SPLITS[panel]
            for name, a in zip(groups, np.split(first, len(groups)), strict=True):
                add(name, a)
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow(
        [
            "panel",
            "task",
            "history",
            "checkpoint",
            "rule",
            "group",
            "cases",
            "solved",
            *["by" + k for k in counts([1])["by"]],
            "capped",
        ]
    )
    w.writerows(rows)
    return s.getvalue()


def run(raw=None, write=False):
    check(raw is not None or not write, "Require raw evidence to write")
    files = inventory("shared-base") | inventory("shared-policy") | inventory(NAME)
    path = DOCS / "discovery.jsonl"
    bank = DOCS / "fixed-bank.json"
    if raw is not None:
        # One row per run keeps the compact ledger diffable.
        data = extract(raw, files)
        ledger = "".join(
            json.dumps(dict(path=k, **v), separators=(",", ":"), allow_nan=False) + "\n"
            for k, v in data.items()
        )
        emit(path, ledger, write)
        emit(bank, fixed(raw, files), write)
    runs = [json.loads(line) for line in path.read_text().splitlines()]
    obj = {v["path"]: v for v in runs}
    check(len(obj) == len(runs), "Duplicate run")
    emit(DOCS / "discovery.csv", audit(obj, files), write)
    b = read(bank)
    a = np.asarray(b["first"])
    check(a.shape == (64, 41) and int((a > 0).any(1).sum()) == b["any_success"], "Bank coverage")
    for name, v in b["chosen"].items():
        check(
            np.isin(v, np.arange(41)).all()
            and int((a[np.arange(64), v] > 0).sum()) == b["solved"][name],
            "Rerank",
        )
    print(
        len(runs),
        "development runs,",
        sum(len(v["rows"]) for v in runs),
        "episodes including repeats,",
        b["solved"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path)
    cli.add_argument("--write", action="store_true")
    run(**vars(cli.parse_args()))
