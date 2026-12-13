"""Reconcile 8,700 familiar Unified attempts, model hashes, actions and paired grades."""

from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from scripts.get_hjepa import FILES

from .exploration import trial
from .familiar import PANELS
from .horizon_report import KEYS, REF, reference
from .horizon_report import TASKS as LONG
from .transcript import DOCS, FITS, TASKS, check, counts, emit, inventory, read, sha
from .transfer import receipt
from .transfer_draw import BASE
from .transfer_lock import lock
from .transfer_report import describe, pair
from .unified_public import OUT, PACING

SHORT = ("panel", "task", "eval_seed", "row", "episode", "start")
EVAL = (42, 43, 44)
FORMATS = {"familiar": ("unified",), "horizon": PACING}


def source(title):
    return list(csv.DictReader((DOCS / (title + ".csv")).read_text().splitlines()))


def check_file(path, raw, index, cfg, signature, visited):
    file = raw / path
    proof = file.with_suffix(".verified.json")
    for f in (file, proof):
        name = str(OUT / f.relative_to(raw))
        check(sha(f.read_bytes()) == index[name]["sha256"], "Release digest")
        visited.add(name)
    obj = read(file)
    check(obj["config"] == cfg, "Changed configuration")
    rec = obj["records"]
    check(receipt(file, signature, rec) == read(proof), "Replay receipt")
    w = 5 if cfg["task"] == "cube" else 2
    hits = [trial(r, w, cfg["budget"]) for r in rec]
    if cfg["offset"] == 25:
        check(obj["summary"] == counts(hits), "Wrong totals")
    return rec


def familiar(raw, manifest, data, sig, visited):
    parsed = {}
    for panel, group in PANELS.items():
        for task in TASKS:
            for e in group:
                for s in FITS:
                    cfg = dict(
                        task=task,
                        policy=data["policies"][str(s)]["unified"],
                        offset=25,
                        budget=50,
                        n=50 if panel == "cold" else 100,
                        history=panel == "official",
                        panel=panel,
                        batch=10,
                        seed=e,
                        smoke=False,
                    )
                    path = Path("familiar") / task / str(s) / f"{panel}_{e}.json"
                    records = check_file(path, raw, manifest, cfg, sig, visited)
                    check(len(records) == cfg["n"], "Draw count")
                    for r in records:
                        key = (
                            panel,
                            task,
                            str(e),
                            *[str(r[k]) for k in ("row", "episode", "start")],
                        )
                        group2 = parsed.setdefault(key, {})
                        check(s not in group2, "Repeat within draw")
                        group2[s] = r["first_hit"]
    buffer = io.StringIO()
    w = csv.writer(buffer, lineterminator="\n")
    w.writerow([*SHORT, *[f"unified_{s}" for s in FITS]])
    for r in source("familiar"):
        key = tuple(r[k] for k in SHORT)
        grades = parsed.pop(key)
        w.writerow([*key, *(grades[s] for s in FITS)])
    check(not parsed, "Unexpected rollouts")
    return buffer.getvalue()


def horizon(raw, manifest, data, sig, visited):
    rows = source("horizon")
    for task, (offset, budget) in LONG.items():
        selected = [x for x in rows if x["task"] == task]
        check(len(selected) == 50, "Reference panel")
        for name in PACING:
            for s in FITS:
                meta = data["policies"][str(s)]["unified"]
                if name == "held_frame":
                    meta = {
                        **meta,
                        "commit": 10,
                        "observations": "hold current image for second block",
                    }
                cfg = dict(
                    task=task,
                    policy=meta,
                    offset=offset,
                    budget=budget,
                    panel=FILES[task][1],
                    seed=42,
                    batch=10,
                    commit=meta["commit"],
                    history=False,
                    variant=name,
                    lock=sig,
                )
                path = Path("horizon") / task / f"{name}_{s}.json"
                rec = check_file(path, raw, manifest, cfg, sig, visited)
                for expected, r in zip(selected, rec, strict=True):
                    check(
                        r["episode"] == int(expected["source_episode"])
                        and r["start"] == int(expected["start"])
                        and r["row"] == int(expected["case"]) * (offset + 1),
                        "Task identity",
                    )
                    expected[f"{name}_{s}"] = r["first_hit"]
    buffer = io.StringIO()
    w = csv.writer(buffer, lineterminator="\n")
    keys = (*KEYS, *(f"{name}_{s}" for name in PACING for s in FITS))
    w.writerow(keys)
    w.writerows([r[k] for k in keys] for r in rows)
    return buffer.getvalue()


def extract(root):
    files = inventory("unified-public")
    data, sig = lock()
    visited = set()
    result = {
        k: f(root, files, data, sig, visited)
        for k, f in (("familiar", familiar), ("horizon", horizon))
    }
    check(visited == set(files) and len(visited) == 204, "Expected files")
    return result


def same(a, b, keys):
    check(all(a[k] == b[k] for k in keys), "Reordered trials")


def results(texts):
    f = list(csv.DictReader(io.StringIO(texts["familiar"])))
    h = list(csv.DictReader(io.StringIO(texts["horizon"])))
    expected = source("familiar")
    long = source("horizon")
    check(len(f) == 2600 and len(h) == 150, "Draw counts")
    for r, t in zip(f, expected, strict=True):
        same(r, t, SHORT)
        r.update(t)
    maze = list(csv.DictReader((REF / "hwm/reference-first.csv").read_text().splitlines()))
    for r, t, ref in zip(h, long, reference(), strict=True):
        same(r, t, KEYS)
        same(r, ref, KEYS)
        r.update(t)
        r.update(ref)
        if r["task"] == "fourroom":
            extra = maze[int(r["case"])]
            same(r, extra, KEYS)
            r.update(extra)
    out = {"familiar": {}, "horizon": {}}
    for panel in PANELS:
        rows = [r for r in f if r["panel"] == panel]
        out["familiar"][panel] = {}
        for task in (*TASKS, "all"):
            block = [r for r in rows if task == "all" or r["task"] == task]
            names = {k: FITS for k in ("unified", "shared", "paths", "e5")}
            out["familiar"][panel][task] = grade(block, names, 50, "episode")
    for task, (_, budget) in LONG.items():
        names = {k: FITS for k in (*PACING, "shared", "paths", "fiber")}
        names.update(hjepa=EVAL, lewm=EVAL)
        if task == "fourroom":
            names["hwm_l3"] = EVAL
        out["horizon"][task] = grade(
            [r for r in h if r["task"] == task], names, budget, "source_episode"
        )
    return dict(
        trials=len(f) * len(FITS) + len(h) * len(PACING) * len(FITS),
        ledgers={k: sha(v.encode()) for k, v in texts.items()},
        registration=lock()[1],
        **out,
    )


def grade(block, names, budget, group):
    scores = {}
    for k, seeds in names.items():
        a = np.array([[int(r[f"{k}_{s}"] or 0) for s in seeds] for r in block])
        check(
            a.shape == (len(block), len(FITS)) and a.min() >= 0 and a.max() <= budget,
            "Out of bounds",
        )
        scores[k] = a
    methods = {k: describe(v, budget) for k, v in scores.items()}
    a = scores["unified"]
    changes = {
        k: pair(a, scores[k], budget) for k in ("shared", "paths", "held_frame") if k in scores
    }
    return dict(
        rows=len(block),
        episodes=len({(r["task"], r[group]) for r in block}),
        unique=len({(r["task"], r[group], r["start"]) for r in block}),
        budget=budget,
        methods=methods,
        against=changes,
    )


def main(raw, write):
    files = {k: BASE / ("public-" + k + ".csv") for k in FORMATS}
    check(raw or not write, "Raw files required")
    texts = extract(raw) if raw else {k: p.read_text() for k, p in files.items()}
    out = results(texts)
    check(out["trials"] == 8700, "Trial count")
    for k, path in files.items():
        emit(path, texts[k], write)
    emit(BASE / "public.json", out, write)
    for key in ("familiar", "horizon"):
        for k, panel in out[key].items():
            d = panel["all"] if key == "familiar" else panel
            print(k, {a: m["solved"] for a, m in d["methods"].items()})
    print("Verified", out["trials"], "attempts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
