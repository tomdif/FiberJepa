"""Verify every command log, then reduce each batch to paired first-hit times."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from experiments.paarbench.analyze_frozen import HASH, audit
from experiments.paarbench.arena import REVISION
from experiments.paarbench.references import PANELS
from experiments.transfer.records import read, require, sha, write

from .audit import DOC
from .panel import N, batches, filename
from .study import ARMS, BOOT, DRAWS, PRIMARY, SEEDS, WIDTH, check, schedule

TIMES = (5, 10, 15, 20, 25, 30, 40, 50, 75, 100)
METHOD = "open_embed"
HEAD = ("shape", "group", "local", "index", "episode", "offset", "environment_seed")
PUB = "adajepa_v2"


def upstream():
    def load(path):
        with (DOC.parent / path).open() as f:
            return {
                (q["shape"], int(q["cohort"]), int(q["local"])): q
                for q in csv.DictReader(f)
                if q["setting"] in ("pushobj", "pushobj_shift")
            }

    first = load("frozen-first.csv")
    second = load("upstream.csv")
    require(len(first) == 1050 and set(first) == set(second), "Public comparison")
    for key, row in first.items():
        for k in ("index", "episode", "offset", "setting"):
            require(row[k] == second[key][k], "Upstream pairing")
        row[PUB] = int(second[key][PUB])
    return first


def columns(kind):
    return [*HEAD, *(f"{tag}_{s}" for tag, s in schedule(kind))]


def timetable(kind):
    for shape, j, ids in batches(kind):
        for row in ids:
            yield (shape, j, *(row[key] for key in HEAD[2:]))


def extract(kind, root):
    ledger = read(Path("benchmarks/artifacts") / f"branch-{kind}.json")["files"]
    original = read(DOC.parent / "segments.json")
    refs = upstream() if kind == "public" else {}
    seen = set()
    start = {}
    opening = {}
    first_five = {}
    full = {}
    hits = []
    for tag, s in schedule(kind):
        times = []
        for shape, j, ids in batches(kind):
            name = Path(tag) / filename(shape, j, s)
            rel = str(Path("results/branch") / kind / name)
            file = root / kind / name
            require(rel not in seen and sha(file) == ledger[rel]["sha256"], "Run identity")
            seen.add(rel)
            meta = read(file)
            offer = meta.pop("opening")
            rows = meta.pop("rows")
            require(
                meta
                == dict(
                    revision=REVISION,
                    kind=kind,
                    tag=tag,
                    fit=s,
                    shape=shape,
                    group=j,
                    targets=original[shape]["sha256"],
                    replayed=True,
                ),
                "Unexpected run",
            )
            require(HASH.fullmatch(offer) and len(rows) == N, "Receipt")
            batch_name = f"{shape}-{j}"
            require(opening.setdefault(batch_name, offer) == offer, "Different opening proposals")
            for i, (row, info) in enumerate(zip(rows, ids, strict=True)):
                require(all(row[k] == v for k, v in info.items()), "Wrong source identifiers")
                key = (shape, j, i)
                pair = (row["start"], row["goal"])
                require(
                    all(HASH.fullmatch(k) for k in pair) and start.setdefault(key, pair) == pair,
                    "Different image pair",
                )
                if refs:
                    require(
                        pair == (refs[key]["start"], refs[key]["goal"]), "Earlier images differ"
                    )
                t = audit(row)
                actions = np.asarray(row["commands"], dtype="<f4")
                require(
                    np.abs(actions).max() <= 1
                    and len(row["frames"]) == 100
                    and all(HASH.fullmatch(k) for k in row["frames"]),
                    "Frame or action",
                )
                # One-shot and recurring versions of the same head must
                # choose exactly the same first five commands.
                once = (tag.removeprefix("open_"), s, *key)
                value = hashlib.sha256(actions[:5].tobytes()).digest()
                require(first_five.setdefault(once, value) == value, "Opening choice mismatch")
                times.append(t)
        hits.append(times)
        full[f"{tag}_{s}"] = hashlib.sha256(np.asarray(times, "u1").tobytes()).hexdigest()
    require(seen == set(ledger), "Unexpected trace files")
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    w.writerow(columns(kind))
    for values, row in zip(timetable(kind), zip(*hits, strict=True), strict=True):
        w.writerow([*values, *row])
    pair_hash = hashlib.sha256(
        "".join("".join(p) for p in start.values()).encode("ascii")
    ).hexdigest()
    return text.getvalue(), dict(opening=opening, first=full, images=pair_hash)


def recover(kind, text, proof):
    r = csv.reader(io.StringIO(text))
    require(next(r) == columns(kind), "Header")
    actions = []
    labels = list(timetable(kind))
    for expected, item in zip(labels, r, strict=True):
        require(list(map(str, expected)) == item[: len(HEAD)], "Episode order")
        actions.append(list(map(int, item[len(HEAD) :])))
    a = np.asarray(actions, dtype=int)
    require(
        a.shape == (len(labels), len(schedule(kind))) and np.isin(a, np.arange(0, 101, 5)).all(),
        "First hits",
    )
    headers = columns(kind)[len(HEAD) :]
    require(
        proof["first"]
        == {
            name: hashlib.sha256(v.astype("u1").tobytes()).hexdigest()
            for name, v in zip(headers, a.T, strict=True)
        },
        "First-hit hashes",
    )
    require(
        set(proof["opening"]) == {f"{shape}-{group}" for shape, group, _ in batches(kind)}
        and all(HASH.fullmatch(h) for h in (*proof["opening"].values(), proof["images"])),
        "Proposal receipts",
    )
    table = {
        tag: a[:, [k for k, (name, s) in enumerate(schedule(kind)) if name == tag]]
        for tag in ARMS[kind]
    }
    if kind == "public":
        records = upstream()
        for row in labels:
            q = records[row[:3]]
            require(
                tuple(map(int, (q["index"], q["episode"], q["offset"]))) == row[3:6],
                "Public source",
            )
        table[PUB] = np.array([records[row[:3]][PUB] for row in labels])[:, None]
    return dict(
        shape=np.array([a[0] for a in labels]),
        episode=np.array([a[4] for a in labels]),
        table=table,
    )


def hit(values, t):
    return ((values > 0) & (values <= t)).astype(int)


def curves(x):
    steps = {str(t): int(hit(x, t).sum()) for t in TIMES}
    return dict(
        attempts=int(x.size),
        hits=steps,
        by_fit={str(t): hit(x, t).sum(0).tolist() for t in (5, 10, 25, 100)},
        mean_capped=round(float(np.where(x > 0, x, 100).mean()), 6),
    )


def boot(episodes, shapes, d):
    """Resample complete source episodes within shapes. Group identical rows for speed."""
    rng = np.random.default_rng(BOOT)
    a = []
    for name in sorted(set(shapes)):
        m = shapes == name
        _, idx, count = np.unique(episodes[m], return_inverse=True, return_counts=True)
        z = np.zeros((len(count), d.shape[1]), dtype=int)
        np.add.at(z, idx, d[m])
        # Each distinct pattern retains the multiplicity and total weight of
        # its source episode. A multinomial is the bootstrap over episodes.
        values, freq = np.unique(np.column_stack((z, count)), axis=0, return_counts=True)
        parts = []
        for _ in range(DRAWS // 500):
            sample = rng.multinomial(len(count), freq / freq.sum(), size=500) @ values
            parts.append(sample[:, :-1] / sample[:, -1:])
        a.append(np.concatenate(parts))
    return np.mean(a, 0)


def compare(table, episode, shape, formal=False):
    items = [(METHOD, k, 10) for k in PRIMARY]
    for k in (
        "bank",
        "open_direct",
        "open_point",
        "open_motion",
        "open_single",
        "open_instant",
        "open_branch",
        "embed",
        PUB,
    ):
        if k in table:
            items.extend((METHOD, k, t) for t in (10, 25, 100))
    for k in ("bank", "direct", "point", PUB):
        if k in table:
            items.extend(("embed", k, t) for t in (10, 25, 100))
    items = list(dict.fromkeys(items))
    cols = max(x.shape[1] for x in table.values())
    deltas = []
    rows = {}
    labels = []
    for x, y, t in items:
        d = hit(table[x], t) - hit(table[y], t)
        require(d.shape == (len(shape), cols), "Matched fits")
        deltas.append(d.sum(1))
        label = f"{x}__{y}__{t}"
        labels.append(label)
        rows[label] = dict(
            pp=round(100 * float(d.mean()), 6),
            wins=int((d == 1).sum()),
            losses=int((d == -1).sum()),
            net_by_fit=d.sum(0).tolist(),
        )
    draws = boot(episode, shape, np.stack(deltas, 1)) * 100.0 / cols
    lo = (1.0 - WIDTH) / 2.0
    q = np.quantile(draws, [0.025, 0.975, lo, 1.0 - lo], axis=0).round(6)
    for j, label in enumerate(labels):
        row = rows[label]
        row["interval95"] = q[:2, j].tolist()
        if formal and j < len(PRIMARY):
            row["family_interval"] = q[2:, j].tolist()
            row["passed"] = bool(q[2, j] > 0 and (j != 0 or row["pp"] >= 2.0))
    return dict(
        pairs=rows,
        passes_all=all(rows[key]["passed"] for key in labels[: len(PRIMARY)]) if formal else None,
    )


def analyze(kind, data):
    table, shape, episode = data["table"], data["shape"], data["episode"]
    out = {}
    for panel in ("pushobj", "pushobj_shift"):
        mask = np.isin(shape, PANELS[panel])
        by = {key: a[mask] for key, a in table.items()}
        result = compare(by, episode[mask], shape[mask], kind == "fresh" and panel == "pushobj")
        result.update(
            draws=int(mask.sum()),
            sources=len(set(zip(shape[mask], episode[mask], strict=True))),
            scores={key: curves(a) for key, a in by.items()},
            shapes={
                s: {k: curves(a[shape == s]) for k, a in table.items()}
                for s in sorted(set(shape[mask]))
            },
        )
        out[panel] = result
    return dict(
        population=kind,
        attempts=sum(x.size for k, x in table.items() if k != PUB),
        fits=[0] if kind == "pilot" else list(SEEDS),
        panels=out,
    )


def main():
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("kind", choices=tuple(ARMS))
    c.add_argument("--root", type=Path)
    c.add_argument("--out", type=Path)
    a = c.parse_args()
    if a.kind != "pilot":
        check()
    dest = a.out or DOC
    stem = dest / a.kind
    csvfile = stem.with_suffix(".csv")
    receipt = dest / (a.kind + "-receipts.json")
    summary = stem.with_suffix(".json")
    if a.out:
        require(a.root, "Trace root")
        a.out.mkdir(parents=True, exist_ok=True)
        text, proof = extract(a.kind, a.root)
        with csvfile.open("x") as f:
            f.write(text)
        write(receipt, proof)
    else:
        text, proof = csvfile.read_text(), read(receipt)
        if a.root:
            require(extract(a.kind, a.root) == (text, proof), "Run log mismatch")
    stats = analyze(a.kind, recover(a.kind, text, proof))
    if a.out:
        write(summary, stats)
    require(read(summary) == stats, "Altered report")
    print(a.kind, stats["attempts"])
    for k, p in stats["panels"].items():
        print(k, p["draws"], p["passes_all"])
        for tag, record in p["scores"].items():
            print(tag, record["attempts"], *(record["hits"][str(t)] for t in (5, 10, 25, 100)))
        for name in PRIMARY:
            print(name, p["pairs"][f"open_embed__{name}__10"])


if __name__ == "__main__":
    main()
