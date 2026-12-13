"""Rebuild cold-start performance on longer public panels and account for retries."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from scripts.get_hjepa import FILES

from .transcript import DOCS, FITS, ROOT, check, emit, inventory, read, sha

REF = Path("benchmarks/hjepa")
TASKS = {"cube": (20, 30), "pusht": (75, 90), "fourroom": (75, 210)}
ARMS = ("shared", "paths")
KEYS = ("task", "case", "source_episode", "start", "budget")
COLS = [f"{k}_{s}" for k in (*ARMS, "first_shared", "first_paths") for s in FITS]


def reference():
    data = list(csv.DictReader((REF / "reference-first.csv").read_text().splitlines()))
    return [r for task in TASKS for r in data if r["task"] == task]


def collect(raw):
    manifest = inventory("shared-horizon")
    methods = read(DOCS / "familiar.json")["evidence"]["methods"]
    items = [{k: r[k] for k in KEYS} for r in reference()]
    seen = set()
    audit = {}
    for task, (offset, budget) in TASKS.items():
        selected = [r for r in items if r["task"] == task]
        for k in ARMS:
            for seed in FITS:
                tag = f"{k}_{seed}"
                expected = methods[tag].copy()
                if k == "paths":
                    expected["long_clock"] = "repeat last cycle after 50"
                cfg = dict(
                    panel=FILES[task][1],
                    task=task,
                    offset=offset,
                    seed=42,
                    budget=budget,
                    batch=10,
                    commit=5,
                    history=False,
                    variant=k,
                    policy=expected,
                )
                controls = []
                for sub in [task, "first"] if task == "fourroom" else [task]:
                    file = Path(sub) / (tag + ".json")
                    buf = (raw / file).read_bytes()
                    key = str(ROOT / "horizon" / file)
                    check(sha(buf) == manifest[key]["sha256"], "Archive record")
                    seen.add(key)
                    obj = json.loads(buf)
                    check(obj["config"] == cfg, "Shared model, goals and clock")
                    digests = []
                    for i, (r, v) in enumerate(zip(selected, obj["records"], strict=True)):
                        hit = v["first_hit"]
                        u = np.asarray(v["actions"], dtype="<f4")
                        check(
                            v["episode"] == int(r["source_episode"])
                            and v["start"] == int(r["start"])
                            and v["row"] == i * (offset + 1),
                            "Public starts",
                        )
                        check(
                            0 <= hit <= budget
                            and bool(hit) == v["success"]
                            and u.shape == (hit or budget, 5 if task == "cube" else 2)
                            and np.abs(u).max() <= 1.000001,
                            "Command limits",
                        )
                        digest = sha(np.pad(u, ((0, budget - len(u)), (0, 0))).tobytes())
                        check(digest == v["actions_sha256"], "Command checksum")
                        digests.append(digest)
                        r[("first_" if sub == "first" else "") + tag] = hit
                    controls.append(digests)
                if task == "fourroom":
                    audit[tag] = sum(a != b for a, b in zip(*controls, strict=True))
    check(seen == set(manifest) and len(seen) == 24, "Archive completeness")
    file = io.StringIO()
    w = csv.DictWriter(file, fieldnames=(*KEYS, *COLS), lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    return file.getvalue(), audit


def scores(m, budget):
    v = np.array(m)
    check(v.shape == (50, 3) and ((v >= 0) & (v <= budget)).all(), "First hits")
    return dict(
        solved=int((v > 0).sum()),
        by_fit=(v > 0).sum(0).tolist(),
        mean=float(np.where(v, v, budget).mean()),
    )


def summarize(text, audit):
    rows = list(csv.DictReader(io.StringIO(text)))
    ref = reference()
    check(len(ref) == len(rows) == 150, "All goals")
    for a, b in zip(rows, ref, strict=True):
        check({k: a[k] for k in KEYS} == {k: b[k] for k in KEYS}, "Pairing")
    out = {}
    for task, (_, budget) in TASKS.items():

        def table(source, arm, fits):
            return [[int(r[f"{arm}_{s}"] or 0) for s in fits] for r in source if r["task"] == task]

        data = {k: scores(table(rows, k, FITS), budget) for k in ARMS}
        for k in ("fiber", "hjepa", "lewm"):
            data[k] = scores(table(ref, k, FITS if k == "fiber" else (42, 43, 44)), budget)
        if task == "fourroom":
            for k in ARMS:
                data["first_" + k] = scores(table(rows, "first_" + k, FITS), budget)
            hwm = list(csv.DictReader((REF / "hwm/reference-first.csv").read_text().splitlines()))
            check(
                [{k: r[k] for k in KEYS} for r in hwm]
                == [{k: r[k] for k in KEYS} for r in rows if r["task"] == task],
                "HWM pair",
            )
            data["hwm"] = scores(table(hwm, "hwm_l3", (42, 43, 44)), budget)
        out[task] = data
        print(task, {k: v["solved"] for k, v in data.items()})
    return dict(csv_sha256=sha(text.encode()), changed_traces=audit, panels=out)


def main(raw, write):
    path = DOCS / "horizon.csv"
    result = DOCS / "horizon.json"
    if raw:
        text, audit = collect(raw)
        emit(path, text, write)
    else:
        check(not write, "Require raw records")
        text = path.read_text()
        audit = read(result)["changed_traces"]
    emit(result, summarize(text, audit), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
