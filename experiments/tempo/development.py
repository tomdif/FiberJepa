"""Regrade exploratory work without reading the registered evaluation.

We selected policies on these cases and searched the simulator for repairs.
None of the resulting scores is a generalization estimate. The diagnostics
folder also contains shorter probes which never constitute scored episodes.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.contour.design import DEV
from experiments.replication.design import COUNT, errors, generate
from experiments.transfer.design import SEEDS, STEPS, Body
from experiments.transfer.records import read, require, sha

from .design import CAPS, END, ROOT
from .statistics import grade

DRAW = 572923
EARLY = "saturated-via-branch-side-flow-value-boost-early-strong"
CANDIDATE = "aimed-via-branch-side-flow-value-boost-early-strong-school-lots-through"
BASE = "aimed-release"
PREFIXES = (15, 14, 12, 10, 8, 6, 4, 0)
PORTFOLIO = read(Path(__file__).with_name("portfolio.json"))
OUTPUT = ROOT / "development"
FILES = ("pilots.csv", "diagnostics.json", "extended.csv")
NAMES = (
    "tempo-dev",
    "time-budget",
    "tempo-diagnosis",
    "tempo-escape",
    "tempo-recovery",
    "tempo-ratchet",
    "tempo-feasible",
    "tempo-witness",
    "tempo-oracle",
    "tempo-suffix",
    "tempo-corner",
)


def pilot(draw, name, seed=0):
    return f"{draw}_{name}_s{seed}"


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def label(folder):
    draw, tag = folder.name.split("_", 1)
    name, seed = tag.rsplit("_s", 1)
    draw, seed = int(draw), int(seed)
    require(draw in dict(DEV) and seed in SEEDS, "Development index")
    return draw, name, seed


def cell(path, cases, body, n):
    record = load(path)
    u = record["actions"]
    require(u.shape == (len(cases), n, 2) and np.isfinite(u).all() and np.abs(u).max() <= 1, path)
    require(record["pose"].shape == (len(cases), n, 3) and np.isfinite(record["pose"]).all(), path)
    first, hold = grade(cases, body, record["pose"])
    require(np.array_equal(record["hold"], hold), f"{path} hold")
    if "first" in record:
        require(np.array_equal(record["first"], first), f"{path} first")
    if "solved" in record:
        require(int(record["solved"]) == int((hold > 0).sum()), f"{path} solved")
    return record


def tally(record):
    first, hold = record["first"], record["hold"]
    return np.array(
        [
            (hold > 0).sum(),
            (first < 0).sum(),
            (first > END).sum(),
            ((first > 0) & (first <= END) & (hold < 0)).sum(),
        ],
        dtype=int,
    )


def inputs(draw):
    settings, rows = generate(draw, dict(DEV)[draw])
    return [(Body(**s["body"]), cases) for s, cases in zip(settings, rows, strict=True)]


def pilots(folder, tables):
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        ["draw", "controller", "fit", "attempts", "solved", "never_entered", "late", "lost_hold"]
    )
    grades = {}
    for sub in sorted(folder.glob("*")):
        if not sub.is_dir():
            continue
        draw, name, seed = label(sub)
        sample = tables[draw]
        require(
            sorted(p.name for p in sub.glob("*.npz"))
            == [f"trial{j:02d}.npz" for j in range(len(sample))],
            sub,
        )
        counts = np.zeros(4, dtype=int)
        ok = []
        for j, (body, cases) in enumerate(sample):
            f = f"trial{j:02d}.npz"
            record = cell(sub / f, cases, body, STEPS)
            if name == BASE and seed == 0:
                old = load(folder / pilot(draw, CANDIDATE) / f)
                for key in ("actions", "pusher", "pose", "hold"):
                    require(np.array_equal(old[key], record[key]), "Deployment parity")
            counts += tally(record)
            ok.append(record["hold"] > 0)
        require(counts.sum() == len(sample) * COUNT, "Pilot count")
        grades[sub.name] = np.stack(ok)
        out.writerow([draw, name, seed, counts.sum(), *counts])
    require(len(grades) == 131, "Expected all exploratory fits")
    return stream.getvalue(), grades


def diagnosis(root, tables):
    summary = {}
    for path in sorted((root / "tempo-diagnosis").glob("*")):
        if not path.is_dir():
            continue
        draw, name, seed = label(path)
        rows = []
        for j, (body, cases) in enumerate(tables[draw]):
            file = f"trial{j:02d}.npz"
            d = load(path / file)
            old = load(root / "tempo-dev" / path.name / file)
            for k in ("hold", "first", "brake"):
                require(np.array_equal(d[k], old[k][:, :END] if k == "brake" else old[k]), k)
            pos, ang = errors(cases, body, old["pose"])
            require(
                np.allclose(pos[:, END - 1], d["d16"], rtol=0, atol=1e-10)
                and np.allclose(np.degrees(ang[:, END - 1]), d["ang16"], rtol=0, atol=1e-10),
                "Final approach",
            )
            a, b, common = (d[k] for k in ("available", "anticipated", "both"))
            require(
                a.shape == (COUNT, END)
                and (common >= 0).all()
                and (common <= np.minimum(a, b)).all()
                and (np.maximum(a, b) <= 384).all(),
                "Counts",
            )
            require(((d["selected_entry"] < 0) | (a > 0)).all(), "Missing chosen proposal")
            rows.append(d)
        block = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        failed = block["hold"] < 0
        possible = (block["available"] > 0).any(1)
        chosen = (block["selected_entry"] > 0).any(1)
        summary[name] = dict(
            seed=seed,
            attempts=len(failed),
            failed=int(failed.sum()),
            no_available_entry=int((failed & ~possible).sum()),
            proposed_entry=int((failed & possible).sum()),
            selected_entry=int((failed & chosen).sum()),
            forecast_entry=int((failed & (block["anticipated"] > 0).any(1)).sum()),
            matched_forecast=int((failed & (block["both"] > 0).any(1)).sum()),
        )
    return summary


def extended(root, tables):
    stream = io.StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(
        [
            "collection",
            "mode",
            "draw",
            "controller",
            "fit",
            "shared_commands",
            "pairs",
            "attempts",
            *[f"by_{c}" for c in CAPS],
        ]
    )
    for collection in ("time-budget", "tempo-recovery", "tempo-escape"):
        for folder in sorted((root / collection).glob("*/*")):
            if not folder.is_dir():
                continue
            mode = folder.parent.name
            if collection == "time-budget":
                draw = DRAW
                name = "contour" if mode == "development" else mode
                seed = int(folder.name[1:])
                mode = "resume"
                n = 60
            else:
                draw, name, seed = label(folder)
                n = 100
            old = root / "tempo-dev" / pilot(draw, name, seed)
            keep = 0 if mode == "roll" else END if mode == "renew" or mode.endswith("16") else STEPS
            groups = []
            counts = Counter()
            for file in sorted(folder.glob("trial*.npz")):
                j = int(file.stem.removeprefix("trial"))
                groups.append(j)
                body, cases = tables[draw][j]
                x = cell(file, cases, body, n)
                src = load(old / file.name)
                for key in ("actions", "pusher", "velocity", "pose"):
                    require(np.array_equal(src[key][:, :keep], x[key][:, :keep]), f"Prefix {file}")
                for cap in CAPS:
                    if cap <= n:
                        counts[cap] += int(((x["hold"] > 0) & (x["hold"] <= cap)).sum())
            require(
                groups == list(range(dict(DEV)[draw]))
                or (collection == "tempo-escape" and groups == [8, 17]),
                folder,
            )
            out.writerow(
                [
                    collection,
                    mode,
                    draw,
                    name,
                    seed,
                    keep,
                    " ".join(map(str, groups)),
                    len(groups) * COUNT,
                    *[counts[k] if k <= n else "" for k in CAPS],
                ]
            )
    return stream.getvalue()


def privileged(root, tables, grades):
    """Verify successful post-hoc action sequences, including their frozen prefixes."""
    result = {name: Counter() for name in ("feasible", "witness", "oracle")}
    base = pilot(DRAW, CANDIDATE)
    rgb = np.stack([grades[pilot(DRAW, k)] for k in PORTFOLIO]).any(0)
    counts = np.zeros(len(PREFIXES), dtype=int)
    supplemental = Counter()
    for j, (body, cases) in enumerate(tables[DRAW]):
        file = f"trial{j:02d}.npz"
        evidence = rgb[j].copy()
        for collection, name in (
            ("feasible", "saturated-via-branch-side"),
            ("witness", EARLY),
            ("oracle", CANDIDATE),
        ):
            source = grades[pilot(DRAW, name)][j]
            folder = root / f"tempo-{collection}"
            if collection == "oracle":
                folder = folder / base
                ids = np.arange(COUNT)
            else:
                ids = np.flatnonzero(~source)
            x = cell(folder / file, cases[ids], body, STEPS)
            if collection != "oracle":
                require(np.array_equal(x["ids"], ids), "Diagnostics use different misses")
            won = x["hold"] > 0
            if collection != "feasible":
                evidence[ids] |= won
            result[collection].update(
                attempts=len(ids),
                solved=int(won.sum()),
                gains=int((won & ~source[ids]).sum()),
                losses=int((~won & source[ids]).sum()),
            )
        missed = np.flatnonzero(~grades[base][j])
        suffix = load(root / "tempo-suffix" / file)
        original = load(root / "tempo-dev" / base / file)["actions"][missed]
        require(
            np.array_equal(suffix["ids"], missed) and np.array_equal(suffix["prefix"], PREFIXES),
            "Wrong failures or prefixes",
        )
        require(
            np.array_equal(suffix["portfolio"], evidence[missed])
            and np.array_equal(suffix["any_rgb"], rgb[j, missed]),
            "Hindsight portfolio",
        )
        require(
            suffix["actions"].shape == (len(missed), len(PREFIXES), STEPS, 2)
            and np.isfinite(suffix["actions"]).all()
            and np.abs(suffix["actions"]).max() <= 1,
            "Suffix search action",
        )
        for i, k in enumerate(PREFIXES):
            require(np.array_equal(suffix["actions"][:, i, :k], original[:, :k]), "Prefix changed")
            first, hold = grade(cases[missed], body, suffix["pose"][:, i])
            require(
                np.array_equal(suffix["first"][:, i], first)
                and np.array_equal(suffix["hold"][:, i], hold),
                "Regraded suffix",
            )
            require(np.array_equal(hold > 0, suffix["round"][:, i] != 0), "Optimizer status")
            counts[i] += int((hold > 0).sum())
        supplemental.update(
            missed=len(missed),
            from_rgb=int(suffix["any_rgb"].sum()),
            from_all_saved=int(suffix["portfolio"].sum()),
        )
    return dict(
        **result,
        suffix=dict(
            **supplemental,
            kept_commands=PREFIXES,
            repaired=counts.tolist(),
            listed_pilots=len(PORTFOLIO),
        ),
    )


def build(root):
    tables = {d: inputs(d) for d in (DRAW, 33460029)}
    simple, grades = pilots(root / "tempo-dev", tables)
    merged = {}
    by_seed = {}
    for draw in tables:
        y = np.stack([grades[pilot(draw, BASE, seed)] for seed in SEEDS])
        by_seed[draw] = y.sum((1, 2)).tolist()
        merged[draw] = dict(all_three=int(y.all(0).sum()), none=int((~y.any(0)).sum()))
    details = dict(
        data="development",
        pilots=len(grades),
        attempts=sum(v.size for v in grades.values()),
        tempo_by_seed=by_seed,
        tempo_agreement=merged,
        proposals=diagnosis(root, tables),
        hindsight=privileged(root, tables, grades),
        files={name: len(list((root / name).rglob("*.npz"))) for name in NAMES},
    )
    return (simple, json.dumps(details, indent=2, allow_nan=False) + "\n", extended(root, tables))


def validate(sources):
    runs, stats, long = sources
    info = json.loads(stats)
    rows = list(csv.DictReader(io.StringIO(runs)))
    require(
        len(rows) == info["pilots"] and sum(int(r["attempts"]) for r in rows) == info["attempts"],
        "Pilot count",
    )
    require(
        len({(r["draw"], r["controller"], r["fit"]) for r in rows}) == len(rows), "Repeated pilot"
    )
    for r in rows:
        total = sum(int(r[k]) for k in ("solved", "never_entered", "late", "lost_hold"))
        require(total == int(r["attempts"]) == dict(DEV)[int(r["draw"])] * COUNT, "Pilot cohort")
    for draw, counts in info["tempo_by_seed"].items():
        hits = {
            int(r["fit"]): int(r["solved"])
            for r in rows
            if r["draw"] == draw and r["controller"] == BASE
        }
        require(counts == [hits[s] for s in SEEDS], "Tempo seed counts")
    for row in csv.DictReader(io.StringIO(long)):
        vals = [int(row[f"by_{t}"]) for t in CAPS if row[f"by_{t}"]]
        require(
            vals == sorted(vals) and 0 <= vals[0] <= vals[-1] <= int(row["attempts"]),
            "Budget curve",
        )
        require(COUNT * len(row["pairs"].split()) == int(row["attempts"]), "Group count")
    for data in info["proposals"].values():
        require(
            data["proposed_entry"] + data["no_available_entry"] == data["failed"]
            and data["matched_forecast"] <= data["proposed_entry"],
            "Proposal accounting",
        )
    return info


def verify(root=None, export=False):
    if export:
        require(root is not None and not OUTPUT.exists(), "Use a new evidence directory")
        result = build(root)
        value = validate(result)
        OUTPUT.mkdir()
        for key, content in zip(FILES, result, strict=True):
            (OUTPUT / key).write_text(content)
        return value
    tables = tuple((OUTPUT / key).read_text() for key in FILES)
    value = validate(tables)
    hashes = read(OUTPUT / "hashes.json")
    require(hashes == {k: sha(OUTPUT / k) for k in FILES}, "Evidence changed")
    for package, fields in (("tempo-development", NAMES[:1]), ("tempo-diagnostics", NAMES[1:])):
        ledger = read(ROOT.parent / "artifacts" / (package + ".json"))["files"]
        count = Counter(Path(k).parts[1] for k in ledger)
        require(dict(count) == {name: value["files"][name] for name in fields}, "Trace inventory")
        if root:
            for path, item in ledger.items():
                require(sha(root / Path(path).relative_to("results")) == item["sha256"], path)
    if root:
        require(tables == build(root), "Regraded development evidence differs")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, help="Path containing tempo-dev and diagnostic folders"
    )
    parser.add_argument("--export", action="store_true")
    command = parser.parse_args()
    info = verify(**vars(command))
    print(
        info["pilots"],
        "pilot configurations",
        info["attempts"],
        "attempts",
        info["hindsight"]["suffix"]["repaired"],
    )
