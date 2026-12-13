"""Reconstruct the four point-maze panels and the paired dynamics-shift test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .analyze_adapters import NUMERIC, STORE, decode, read, selection, text
from .paired import num
from .references import COHORTS, trace, verify
from .registry import HERE, check, sha

MEDIUM = "maze_medium"
SHIFTS = ("maze_medium_low_density", "maze_medium_high_damping")
DIVERSE = "maze_diverse"
PANELS = (MEDIUM, *SHIFTS, DIVERSE)
METHOD = "fiber_transport"
CONTROL = "transport_off"
BASELINES = ("frozen", "adajepa_v2")
OUT = HERE / "maze"
HEADER = ("method", "setting", "cohort", "seed", "index", "first")
TEST = [f"test{s}" for s in COHORTS]
REPS = 20000
SEED = 1653201


def folder(panel):
    return "heldout_layouts" if panel == DIVERSE else "medium"


def panels(tag):
    return SHIFTS if tag == CONTROL else PANELS


def references(root):
    """Verify the upstream revision and target identity before reading reference scores."""

    def git(*args):
        return subprocess.check_output(["git", "-C", root, *args], text=True).strip()

    rev = check()["benchmark"]
    verify(git("rev-parse", "HEAD") == rev, "Benchmark revision")
    verify(
        not git(
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            "results",
            "eval_outputs",
            "TARGETS.sha256",
        ),
        "Changed upstream records",
    )
    targets = {}
    for row in (root / "TARGETS.sha256").read_text().splitlines():
        if "data/maze_eval/" in row:
            h, path = row.split()
            verify(sha(root / path) == h, "Target digest")
            targets[path] = h
    expected = {
        f"data/maze_eval/{p}/seed_{s}.pkl" for p in (MEDIUM, DIVERSE) for s in (0, *COHORTS)
    }
    verify(expected == set(targets), "Missing targets")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    hashes = {}
    for tag in BASELINES:
        for panel in PANELS:
            path = root / "results" / tag / (panel + ".json")
            summary = read(path)
            verify(
                summary["complete"]
                and summary["n"] == 150
                and summary["method"] == tag
                and summary["setting"] == panel
                and summary["episode_isolated"] == (tag == "adajepa_v2"),
                "Public results",
            )
            h = hashlib.sha256()
            count = 0
            for seed in COHORTS:
                cohort = f"test{seed}"
                base = root / "eval_outputs" / tag / panel / cohort / folder(panel)
                dirs = [base] if tag == "frozen" else [base / f"ep{i:03d}" for i in range(50)]
                times = []
                for d in dirs:
                    p = d / "episodes.jsonl"
                    h.update(bytes.fromhex(sha(p)))
                    times.extend(trace(p, 50 if tag == "frozen" else 1))
                hits = sum(v > 0 for v in times)
                block = summary["test_cohorts"][cohort]
                verify(
                    block["seed"] == seed
                    and block["complete"]
                    and block["n"] == len(times) == 50
                    and abs(hits / 50 - block["success"]) < 1e-10,
                    "Reference cohort",
                )
                count += hits
                writer.writerows([tag, panel, cohort, seed, i, t] for i, t in enumerate(times))
            verify(abs(count / 150 - summary["success"]) < 1e-10, "Reference pooled result")
            hashes[tag + "/" + panel] = dict(
                summary=sha(path), ordered_traces=h.hexdigest(), hits=count
            )
    return dict(revision=rev, targets=targets, identity=hashes), buf.getvalue()


def export(source, store):
    """Keep numeric records only. Control reuses the selected source rate."""
    info = {}
    for tag in (METHOD, CONTROL):
        info[tag] = {}
        for panel in panels(tag):
            path = source / "results" / tag / f"{panel}.json"
            summary = read(path)
            verify(
                summary["method"] == METHOD
                and summary["setting"] == panel
                and summary["submission"] == (tag == METHOD),
                "Method identity",
            )
            if tag == METHOD:
                verify(
                    summary["complete"]
                    and summary["episode_isolated"] is False
                    and summary["n"] == 150
                    and summary["selection_cohort_seed"] == 0,
                    "Incomplete result",
                )
            else:
                verify(summary["tag"] == CONTROL, "Wrong control")
            record = dict(
                sha256=sha(path),
                params=summary["params"],
                selection_rule=summary.get("selection_rule", "Reuse the full Transport rate"),
                selection_cost_columns=summary.get("selection_cost_columns", 0),
                selection_cost_basis=summary.get("selection_cost_basis", "ablation"),
                success=summary.get("success", summary.get("pooled_success")),
                columns={},
            )
            base = source / "eval_outputs" / tag
            n = record["selection_cost_columns"] if panel == MEDIUM else 0
            for cohort in [*(f"select{i:02d}" for i in range(n)), *TEST]:
                test = cohort in TEST
                directory = base / panel / cohort if test else base / cohort / panel / "selection"
                result = directory / "column_summary.json"
                row = read(result)
                if test:
                    key = "test_cohorts" if tag == METHOD else "cohorts"
                    verify(row == summary[key][cohort], "Column mismatch")
                out = store / tag / panel / cohort
                out.mkdir(parents=True, exist_ok=False)
                file = out / (folder(panel) + ".jsonl")
                shutil.copyfile(directory / folder(panel) / "episodes.jsonl", file)
                _, meta = decode(file)
                record["columns"][cohort] = dict(
                    **{k: row[k] for k in NUMERIC}, sha256=sha(result), trace=meta
                )
            info[tag][panel] = record
    return info


def tabulate(info, store):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    for tag, index in info.items():
        for panel, z in index.items():
            for cohort, col in z["columns"].items():
                path = store / tag / panel / cohort / (folder(panel) + ".jsonl")
                first, meta = decode(path)
                verify(meta == col["trace"], path)
                writer.writerows(
                    [tag, panel, cohort, col["seed"], i, t] for i, t in enumerate(first)
                )
    return buf.getvalue()


def events(table, order, info=None):
    raw = csv.reader(io.StringIO(table))
    verify(next(raw) == list(HEADER), "Case header")
    times = {}
    for tag in order:
        times[tag] = {}
        for panel in panels(tag):
            cols = info[tag][panel]["columns"] if info else None
            values = []
            for cohort in cols if cols is not None else TEST:
                seed = int(cohort[4:]) if cohort in TEST else 0
                group = []
                for i in range(50):
                    row = next(raw)
                    verify(
                        row[:-1] == [tag, panel, cohort, str(seed), str(i)], "Invalid case order"
                    )
                    first = int(row[-1])
                    verify(first in range(0, 101, 5), "Invalid checkpoint")
                    group.append(first)
                if cols is not None:
                    col = cols[cohort]
                    ratio = np.mean(np.array(group) > 0)
                    verify(
                        abs(ratio - col["success"]) < 1e-10
                        and col["success_by_shape"] == {folder(panel): col["success"]},
                        "First hits disagree",
                    )
                if seed:
                    values.extend(group)
            verify(len(values) == 150, "Expected all test cohorts")
            v = np.asarray(values)
            if cols is not None:
                verify(
                    abs(np.mean(v > 0) - info[tag][panel]["success"]) < 1e-10, "Wrong pooled result"
                )
            times[tag][panel] = v
    verify(next(raw, None) is None, "Unexpected records")
    return times


def validate(info, manifest=None):
    verify(list(info) == [METHOD, CONTROL], "Arms")
    main = info[METHOD][MEDIUM]
    expected = dict(
        pred_lr=main["params"]["pred_lr"], mix=0.0, strength=0.8, steps=5, horizon=5, memory=6
    )
    costs = main["selection_cost_columns"]
    files = {}
    for tag, index in info.items():
        verify(tuple(index) == panels(tag), "Missing settings")
        for panel, meta in index.items():
            primary = panel == MEDIUM
            settings = expected if tag == METHOD else dict(expected, strength=0.0)
            verify(meta["params"] == settings, "Unexpected parameters")
            basis = "selected" if primary else "inherited" if tag == METHOD else "ablation"
            verify(
                meta["selection_cost_columns"] == (costs if tag == METHOD else 0)
                and meta["selection_cost_basis"] == basis,
                "Selection reuse",
            )
            labels = [f"select{i:02d}" for i in range(costs if primary else 0)] + TEST
            verify(list(meta["columns"]) == labels, "Selection and test split")
            for label, c in meta["columns"].items():
                test = label in TEST
                verify(
                    c["setting"] == panel
                    and c["cohort"] == (label if test else "selection")
                    and c["tag"] == (tag if test else f"{tag}/{label}")
                    and c["seed"] == (int(label[4:]) if test else 0),
                    "Column identity",
                )
                verify(
                    c["complete"]
                    and not c["failures"]
                    and c["n_evals"] == c["n"] == 50
                    and c["trace"]["replans"] == 1000
                    and c["wall_seconds"] > 0,
                    "Unfinished or invalid column",
                )
                if test:
                    verify(c["params"] == settings, "Test options")
                files[str(STORE / tag / panel / label / (folder(panel) + ".jsonl"))] = c["trace"][
                    "sha256"
                ]
    if manifest is not None:
        verify(files == {k: v["sha256"] for k, v in manifest["files"].items()}, "Trace identity")
    return selection("transport", main["columns"], expected)


def paired(a, b):
    """Use identical seed and puzzle index, taking the two perturbations together."""
    verify(a.shape == b.shape == (2, 150), "Dynamics panel dimensions")
    gain = (a > 0).astype(float) - (b > 0)
    change = gain.mean(0)
    gen = np.random.Generator(np.random.PCG64(SEED))
    pick = gen.integers(0, 150, size=(REPS, 150))
    lo, hi = np.quantile(change[pick].mean(1) * 100, [0.025, 0.975])
    return dict(
        change_pp=num(100 * change.mean()),
        ci95_pp=[num(lo), num(hi)],
        units=len(change),
        wins=int((gain > 0).sum()),
        losses=int((gain < 0).sum()),
        ties=int((gain == 0).sum()),
        seed=SEED,
        draws=REPS,
    )


def analyze(info, provided, table, manifest=None):
    tuning = validate(info, manifest)
    scores = events(provided, BASELINES)
    scores.update(events(table, (METHOD, CONTROL), info))

    def combined(tag):
        return np.stack([scores[tag][name] for name in SHIFTS])

    primary = paired(combined(METHOD), combined(CONTROL))
    report = {}
    for panel in PANELS:
        row = {}
        hits = scores[METHOD][panel] > 0
        for tag, settings in scores.items():
            if panel not in settings:
                continue
            v = settings[panel]
            passed = v > 0
            entry = dict(
                hits=int(passed.sum()),
                n=len(v),
                rate=num(passed.mean()),
                by_checkpoint=[int(((v > 0) & (v <= i)).sum()) for i in range(5, 101, 5)],
            )
            if tag != METHOD:
                entry.update(
                    transport_minus_pp=num(100 * (hits.mean() - passed.mean())),
                    transport_only=int((hits & ~passed).sum()),
                    other_only=int((passed & ~hits).sum()),
                )
            if tag in info:
                test = [info[tag][panel]["columns"][c] for c in TEST]
                entry.update(
                    wall_seconds=num(sum(c["wall_seconds"] for c in test)),
                    batch_planner_s=num(sum(c["trace"]["batch_planner_s"] for c in test)),
                    batch_adapt_s=num(sum(c["trace"]["batch_adapt_s"] for c in test)),
                    peak_mb=max(c["trace"]["peak_mb"] for c in test),
                )
            row[tag] = entry
        report[panel] = row
    return dict(
        benchmark=check()["benchmark"],
        selection=tuning,
        transport_minus_off=primary,
        settings=report,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--references", type=Path)
    cli.add_argument("--collect", type=Path)
    cli.add_argument("--traces", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()

    def output(name, body):
        f = OUT / name
        if args.write:
            with f.open("x") as stream:
                stream.write(body)
        else:
            verify(f.read_text() == body, name)

    if args.references:
        meta, csv_text = references(args.references)
        scores = events(csv_text, BASELINES)
        output("reference.json", text(meta))
        output("reference.csv", csv_text)
        print(
            "Verified",
            sum(len(v) for t in scores.values() for v in t.values()),
            "upstream episodes",
        )
        return
    if args.collect:
        verify(args.write and args.traces is None, "Collect with --write only")
        info = export(args.collect, STORE)
        data = tabulate(info, STORE)
    else:
        verify(not args.write, "Provide a source")
        info = read(OUT / "panels.json")
        data = tabulate(info, args.traces) if args.traces else (OUT / "first.csv").read_text()
    manifest = None if args.write else read(HERE.parent / "artifacts/paar-maze.json")
    report = analyze(info, (OUT / "reference.csv").read_text(), data, manifest)
    output("panels.json", text(info))
    output("first.csv", data)
    output("results.json", text(report))
    print(report["transport_minus_off"])


if __name__ == "__main__":
    main()
