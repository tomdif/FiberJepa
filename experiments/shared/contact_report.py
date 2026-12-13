"""Which component of the joint success criterion was still missing?"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .contact_audit import COLUMNS, LIMITS, OUT, SOURCES, N, grid, path, relative
from .transcript import DOCS, FITS, check, emit, inventory, read, sha

FOLDER = DOCS / "diagnosis"
BUNDLES = {
    "initial": ("unified-errors", ("long", "public", "short"), 4272),
    "sparse": ("unified-sparse-errors", ("ten",), 10008),
}
ID = ("group", "fit", "method", "eval_seed", "index", "row", "episode", "start", "first")
FLAGS = ("finger_close", "block_close", "angle_close", "object_close", "joint_position", "contact")
FIELDS = (
    *ID,
    "commands",
    "first_contact",
    "contact_steps",
    *FLAGS,
    "best_step",
    "finger",
    "block",
    "angle",
    "position",
    "worst_ratio",
    "min_finger",
    "min_block",
    "min_angle",
    "final_finger",
    "final_block",
    "final_angle",
    "initial_finger",
    "initial_block",
    "initial_angle",
)


def measure(r, limit):
    a = np.asarray(r["steps"], float)
    h = r["first"]
    check(0 <= h <= limit and a.shape == (h or limit, 4), "Trajectory")
    q, b, t, c = a.T
    check(
        np.isfinite(a).all() and a.min() >= 0 and max(t) <= 180.0001 and np.isin(c, [0, 1]).all(),
        "Units",
    )
    pos = np.hypot(q, b)
    ratio = np.maximum(pos, t) / 20
    check(np.array_equal(np.flatnonzero(ratio < 1), [h - 1] if h else []), "Success mismatch")
    best = int(np.argmin(ratio))
    flags = (q < 20, b < 20, t < 20, (b < 20) & (t < 20), pos < 20, c > 0)
    facts = (
        q[best],
        b[best],
        t[best],
        pos[best],
        ratio[best],
        q.min(),
        b.min(),
        t.min(),
        q[-1],
        b[-1],
        t[-1],
        *r["initial"][:3],
    )
    return [
        len(a),
        int(c.argmax() + 1) if c.any() else 0,
        int(c.sum()),
        *(int(k.any()) for k in flags),
        best + 1,
        *(round(float(v), 8) for v in facts),
    ]


def extract(raw, name):
    tag, groups, n = BUNDLES[name]
    digest = inventory(tag)
    visited = set()
    data = io.StringIO()
    w = csv.writer(data, lineterminator="\n")
    w.writerow(FIELDS)
    for group in groups:
        origin = inventory(SOURCES[group])
        for args in grid(group):
            file = relative(*args)
            address = str(OUT / file)
            visited.add(address)
            check(sha((raw / file).read_bytes()) == digest[address]["sha256"], "Diagnostic trace")
            d = read(raw / file)
            source = path(*args)
            cert = source.with_suffix(".verified.json")
            check(d["trace"] == str(source) and d["columns"] == list(COLUMNS), "Provenance")
            check(
                d["source"]["file"] == origin[str(source)]["sha256"]
                and sha((json.dumps(d["source"], indent=2) + "\n").encode())
                == origin[str(cert)]["sha256"],
                "Original replay receipt",
            )
            rows = d["records"]
            check(
                len(rows) == N[group]
                and d["source"]["records"] == len(rows)
                and sha(b"".join(bytes.fromhex(r["actions"]) for r in rows))
                == d["source"]["commands"],
                "Replayed action hashes",
            )
            for i, r in enumerate(rows):
                check(r["index"] == i, "Order")
                w.writerow([*args, *(r[k] for k in ID[4:]), *measure(r, LIMITS[group])])
    check(visited == set(digest) and len(data.getvalue().splitlines()) == n + 1, "Full release")
    return data.getvalue()


def describe(rows):
    bad = [r for r in rows if not int(r["first"])]
    fails = Counter((int(r["eval_seed"]), int(r["index"])) for r in bad)

    def get(k):
        return np.asarray([float(r[k]) for r in bad])

    position = get("position") >= 20
    angle = get("angle") >= 20
    ever = {k: int(get(k).sum()) for k in FLAGS}
    return dict(
        trials=len(rows),
        misses=len(bad),
        commands=sum(int(r["commands"]) for r in rows),
        missed_cases=len(fails),
        failed_all=[list(k) for k in sorted(fails) if fails[k] == len(FITS)],
        ever=ever,
        object_without_joint=sum(
            int(r["object_close"]) and not int(r["joint_position"]) for r in bad
        ),
        position_only=int((position & ~angle).sum()),
        angle_only=int((angle & ~position).sum()),
        both=int((position & angle).sum()),
        within_125_percent=int((get("worst_ratio") < 1.25).sum()),
        far_finger_at_end=int((get("final_finger") >= 300).sum()),
        median_best={
            k: round(float(np.median(get(k))), 5)
            for k in ("finger", "block", "angle", "position", "worst_ratio")
            if bad
        },
    )


def report(text, name):
    table = csv.DictReader(io.StringIO(text))
    check(tuple(table.fieldnames) == FIELDS, "Columns")
    groups = {}
    for group in BUNDLES[name][1]:
        for args in grid(group):
            key = group + "/" + args[2]
            collection = groups.setdefault(key, [])
            for j in range(N[group]):
                r = next(table)
                check(
                    (r["group"], int(r["fit"]), r["method"], int(r["eval_seed"])) == args
                    and int(r["index"]) == j,
                    "Grid",
                )
                check(all(int(r[k]) in (0, 1) for k in FLAGS), "Flags")
                check(int(r["commands"]) == (int(r["first"]) or LIMITS[group]), "Length")
                collection.append(r)
    check(next(table, None) is None and sum(map(len, groups.values())) == BUNDLES[name][2], "Count")
    return dict(ledger=sha(text.encode()), panels={k: describe(v) for k, v in groups.items()})


def main(name, raw, write):
    file = FOLDER / (name + ".csv")
    check(raw or not write, "Require the native replays")
    text = extract(raw, name) if raw else file.read_text()
    stats = report(text, name)
    emit(file, text, write)
    emit(FOLDER / (name + ".json"), stats, write)
    for k, v in stats["panels"].items():
        print(
            k, v["trials"], v["misses"], v["ever"], v["position_only"], v["angle_only"], v["both"]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=BUNDLES, default="initial", nargs="?")
    p.add_argument("--raw", type=Path)
    p.add_argument("--write", action="store_true")
    main(**vars(p.parse_args()))
