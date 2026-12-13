"""Regrade the transferred controllers without reading the upstream images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from experiments.orbit.checkpoints import FITS
from experiments.orbit.study import read
from experiments.paarbench.analyze_frozen import HASH, audit
from experiments.paarbench.paired import clustered, summary
from experiments.paarbench.references import verify
from experiments.paarbench.registry import sha

from .run import OUT
from .segments import FOLDER, PILOT, TEST, N, panel, sets, short
from .study import ARMS, CAPS, CONTRASTS, DRAWS, LOCK, PRACTICE, PRIMARY, SEED, check

ID = ("index", "episode", "offset", "environment_seed")
HEADER = (
    "controller",
    "fit",
    "shape",
    "group",
    "local",
    *ID,
    "start",
    "goal",
    "first",
    "symmetric_first",
    "commands",
    "frames",
)
PERIOD = {"I": np.pi, "square": np.pi / 2, "small_tee": 2 * np.pi}


def symmetric_first(checks, name):
    """Diagnostic alone. Ignore visually indistinguishable turns in the angle grade."""
    period = PERIOD[name]
    for t, (_, finger, body, angle, _) in enumerate(checks, 1):
        gap = abs((angle + period / 2) % period - period / 2)
        if np.hypot(finger, body) < 20 and gap < np.pi / 9:
            return t * 5
    return 0


def schedule(kind):
    if kind == "practice":
        return PRACTICE, (0,), PILOT
    verify(kind == "reserve", "Panel")
    return ARMS, FITS, TEST


def generate(kind, folder):
    arms, fits, _ = schedule(kind)
    source = panel()
    manifest = FOLDER.parents[1] / "artifacts" / f"turns-{kind}.json"
    records = read(manifest)["files"]
    revision = read(FOLDER.parent / "orbit/lock.json")["design"]["benchmark"]
    used = set()
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(HEADER)
    for tag in arms:
        for fit in fits:
            for name, j in sets(kind):
                rel = Path(kind) / tag / short(name, j, fit)
                key = str(OUT / rel)
                verify(key not in used and sha(folder / rel) == records[key]["sha256"], key)
                used.add(key)
                batch = read(folder / rel)
                rows = batch.pop("rows")
                verify(
                    batch
                    == dict(
                        revision=revision,
                        kind=kind,
                        shape=name,
                        tag=tag,
                        targets=source[name]["targets"],
                        fit=fit,
                        group=j,
                        replayed=True,
                    ),
                    "Header",
                )
                verify(len(rows) == N, "Batch size")
                for i, r in enumerate(rows):
                    row = source[name]["cases"][j * N + i]
                    verify(all(r[k] == value for k, value in row.items()), "Different input")
                    first = audit(r)
                    relaxed = symmetric_first(r["checks"], name)
                    verify(np.abs(r["commands"]).max() <= 1, "Unbounded action")
                    hashes = r["frames"]
                    verify(len(hashes) == 100 and all(HASH.fullmatch(h) for h in hashes), "Video")
                    fingerprint = hashlib.sha256("".join(hashes).encode("ascii")).hexdigest()
                    writer.writerow(
                        [
                            tag,
                            fit,
                            name,
                            j,
                            i,
                            *[r[k] for k in ID],
                            r["start"],
                            r["goal"],
                            first,
                            relaxed,
                            r["action_sha256"],
                            fingerprint,
                        ]
                    )
    verify(used == set(records), "Incomplete release")
    return output.getvalue()


def parse(kind, text):
    arms, fits, _ = schedule(kind)
    sources = panel()
    rows = csv.DictReader(io.StringIO(text))
    verify(tuple(rows.fieldnames) == HEADER, "Columns")
    paired = {}
    values = {}
    refs = []
    for tag in arms:
        results = []
        for fit in fits:
            data = []
            for name, j in sets(kind):
                for i in range(N):
                    r = next(rows)
                    header = tag, str(fit), name, str(j), str(i)
                    verify(tuple(r[k] for k in HEADER[:5]) == header, "Trial order")
                    label = sources[name]["cases"][N * j + i]
                    verify(all(int(r[k]) == label[k] for k in ID), "Segment")
                    for k in ("start", "goal", "frames", "commands"):
                        verify(HASH.fullmatch(r[k]), k)
                    target = r["start"], r["goal"]
                    key = name, j, i
                    verify(paired.setdefault(key, target) == target, "Images differ")
                    first, relaxed = int(r["first"]), int(r["symmetric_first"])
                    verify(first in range(0, 101, 5) and relaxed in range(0, 101, 5), "Time")
                    verify(not first or (0 < relaxed <= first), "Invalid visual grade")
                    verify(name != "small_tee" or relaxed == first, "Asymmetry")
                    data.append((first, relaxed, r["commands"], r["frames"]))
                    if tag == arms[0] and fit == fits[0]:
                        refs.append((name, int(r["episode"])))
            results.append(data)
        values[tag] = {
            "first": np.array([[t[0] for t in group] for group in results], dtype=int).T,
            "visual": np.array([[t[1] for t in group] for group in results], dtype=int).T,
            "commands": np.array([[t[2] for t in group] for group in results]).T,
            "frames": np.array([[t[3] for t in group] for group in results]).T,
        }
    verify(next(rows, None) is None, "Unmatched trials")
    names, eps = zip(*refs, strict=True)
    return values, np.array(names), np.array(eps)


def contrasts(a, b, t):
    new = (a > 0) & (a <= t)
    old = (b > 0) & (b <= t)
    diff = new.astype(int) - old.astype(int)
    return dict(
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        ties=int((diff == 0).sum()),
        starts_better=int((diff.mean(-1) > 0).sum()),
        starts_worse=int((diff.mean(-1) < 0).sum()),
        by_fit_net=diff.sum(0).tolist(),
    ), diff.mean(-1)


def analyze(kind, text):
    arms, fits, groups = schedule(kind)
    values, names, eps = parse(kind, text)
    shapes = list(dict.fromkeys(names.tolist()))
    estimates = {}
    for tag in arms:
        v = values[tag]
        f = v["first"]
        verify(f.shape == (N * groups * len(shapes), len(fits)), "Shape")
        estimates[tag] = dict(
            overall=summary(f),
            all_fits=int((f > 0).all(-1).sum()),
            no_fit=int((f == 0).all(-1).sum()),
            by_fit={str(k): summary(h) for k, h in zip(fits, f.T, strict=True)},
            by_shape={name: summary(f[names == name]) for name in shapes},
            diagnostic={name: summary(v["visual"][names == name]) for name in shapes},
        )
    pairs = [(tag, "rim") for tag in arms[1:]] if kind == "practice" else CONTRASTS
    comparisons = {}
    outputs, columns = [], []
    for new, old in pairs:
        data = {}
        for t in CAPS:
            value, means = contrasts(values[new]["first"], values[old]["first"], t)
            value["primary"] = kind == "reserve" and (new, old, t) == PRIMARY
            value["by_shape_net"] = {
                name: int(np.rint(means[names == name].sum() * len(fits))) for name in shapes
            }
            data[str(t)] = value
            columns.append(means)
            outputs.append(value)
        for k in ("frames", "commands"):
            data["different_" + k] = {
                name: int((values[new][k] != values[old][k])[names == name].sum())
                for name in shapes
            }
        comparisons[new + "__" + old] = data
    if kind == "reserve":
        ci = clustered(eps, np.stack(columns, -1), names, n=DRAWS, seed=SEED)
        for row, limits in zip(outputs, ci, strict=True):
            row.update(limits)
    result = dict(
        kind=kind,
        starts=len(names),
        records=len(names) * len(arms) * len(fits),
        fits=list(fits),
        estimates=estimates,
        comparisons=comparisons,
    )
    if kind == "reserve":
        primary = comparisons["__".join(PRIMARY[:2])][str(PRIMARY[-1])]
        result.update(
            registration=sha(LOCK),
            primary=list(PRIMARY),
            draws=DRAWS,
            seed=SEED,
            positive_primary=primary["interval_pp"][0] > 0,
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("practice", "reserve"))
    cli.add_argument("--root", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    kind = args.kind
    if kind == "reserve":
        check()
    table = FOLDER / (kind + ".csv")
    result = FOLDER / (kind + ".json")
    text = generate(kind, args.root) if args.root else table.read_text()
    rows = analyze(kind, text)
    formatted = json.dumps(rows, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.write:
        verify(args.root is not None, "Need complete raw records")
        for file, content in [(table, text), (result, formatted)]:
            with file.open("x") as f:
                f.write(content)
    verify(text == table.read_text(), "First hits changed")
    verify(formatted == result.read_text(), "Reported results changed")
    print("Verified", rows["records"], kind, "trials")
    for tag, h in rows["estimates"].items():
        print(tag, [x["hits"] for x in h["by_shape"].values()], h["overall"]["by_25"])


if __name__ == "__main__":
    main()
