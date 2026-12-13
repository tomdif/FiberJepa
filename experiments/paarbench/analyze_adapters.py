"""Check local upstream adapter runs, including all selection and test columns.

Use --collect only on a completed PAARBench checkout. The exported tables
contain no benchmark data or weights. With --traces, rebuild every first hit
from the per-replan records before reproducing the paired intervals.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
from pathlib import Path

import numpy as np

from .paired import clustered, compare, num
from .references import COHORTS, KEYS, PANELS, ROOT, cases, verify
from .registry import HERE, check, sha

METHODS = {
    "response": "fiber_response",
    "bridge": "fiber_bridge",
    "control": "bridge_no_mix",
    "chart": "fiber_chart",
    "delta": "fiber_delta",
}
MEASUREMENTS = ("state_dist", "visual_dist", "proprio_dist")
BATCH = ("planner_s", "adapt_s", "adapt_peak_mb")
FIELDS = {"replan", "episode_local", "success", "cumulative_success", *MEASUREMENTS, *BATCH}
STORE = Path("results/paarbench")
ORDER = ("pushobj", "pushobj_shift", "pusht")
COLUMNS = ["column", *KEYS, "first"]
NUMERIC = (
    "complete",
    "setting",
    "cohort",
    "seed",
    "tag",
    "n_evals",
    "n",
    "params",
    "success_by_shape",
    "success",
    "failures",
    "wall_seconds",
)


def read(path):
    return json.loads(path.read_text())


def text(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def shape_folder(shape):
    return "plus" if shape == "+" else shape


def decode(path):
    """There are 20 batch calls, each containing 50 ordered scene rows."""
    first = np.zeros(50, dtype=int)
    rows = path.read_text().splitlines()
    verify(len(rows) == 1000, path)
    timing = []
    for i, line in enumerate(rows):
        r = json.loads(line)
        k, t = divmod(i, 50)
        verify(set(r) == FIELDS and (r["replan"], r["episode_local"]) == (k, t), path)
        verify(type(r["success"]) is bool and type(r["cumulative_success"]) is bool, path)
        verify(
            all(
                type(r[f]) in (int, float) and np.isfinite(r[f]) and r[f] >= 0
                for f in (*MEASUREMENTS, *BATCH)
            ),
            path,
        )
        if r["success"] and first[t] == 0:
            first[t] = 5 * (k + 1)
        verify((first[t] > 0) == r["cumulative_success"], f"Cumulative hit {path}:{i}")
        batch = [r[f] for f in BATCH]
        if t == 0:
            timing.append(batch)
        verify(batch == timing[-1], "Per-batch time or memory changed within batch")
    time = np.array(timing)
    return first, dict(
        sha256=sha(path),
        replans=len(rows),
        batch_planner_s=num(time[:, 0].sum()),
        batch_adapt_s=num(time[:, 1].sum()),
        peak_mb=num(time[:, 2].max()),
    )


def labels(panel, seed):
    if seed:
        return [k for k in cases(panel) if k[2] == seed]
    manifest = read(HERE / "segments.json")
    return [
        (panel, s, seed, *[int(row[k]) for k in KEYS[3:]])
        for s in PANELS[panel]
        for row in manifest[s]["cases"]["0"]
    ]


def panels(kind):
    return ("pushobj_shift",) if kind == "control" else ORDER


def extract(kind, source, dest):
    """Export the complete scheduler results and only the numeric per-replan logs."""
    method = METHODS[kind]
    exported = {}
    runs = source / "eval_outputs" / method
    for panel in panels(kind):
        summary = source / "results" / method / (panel + ".json")
        result = read(summary)
        verify(
            result["setting"] == panel
            and result["method"] == ("fiber_bridge" if kind == "control" else method),
            "Report identity",
        )
        verify(result["submission"] == (kind != "control"), "Report type")
        if kind == "control":
            verify(result["tag"] == method and result["params"]["mix"] == 0, "Control")
        else:
            verify(
                result["complete"]
                and result["n"] == len(cases(panel))
                and result["episode_isolated"] is False
                and result["selection_cohort_seed"] == 0,
                "Incomplete or isolated run",
            )
        items = {}
        if panel != "pushobj_shift":
            for j in range(result["selection_cost_columns"]):
                items[f"select{j:02d}"] = runs / f"select{j:02d}" / panel / "selection"
        for seed in COHORTS:
            items[f"test{seed}"] = runs / panel / f"test{seed}"
        cols = {}
        for tag, folder in items.items():
            path = folder / "column_summary.json"
            row = read(path)
            if tag.startswith("test"):
                line = result["cohorts" if kind == "control" else "test_cohorts"][tag]
                verify(row == line, "Cohort summary mismatch")
            output = dest / method / panel / tag
            output.mkdir(parents=True, exist_ok=False)
            numeric = {k: row[k] for k in NUMERIC}
            numeric["sha256"] = sha(path)
            numeric["traces"] = {}
            for shape in PANELS[panel]:
                base = shape_folder(shape)
                log = folder / base / "episodes.jsonl"
                data = output / (base + ".jsonl")
                shutil.copyfile(log, data)
                _, metrics = decode(data)
                numeric["traces"][shape] = metrics
            cols[tag] = numeric
        exported[panel] = dict(
            sha256=sha(summary),
            params=result["params"],
            selection_rule=result.get("selection_rule", "Reuse the full Bridge rate"),
            selection_cost_columns=result.get("selection_cost_columns", 0),
            selection_cost_basis=result.get("selection_cost_basis", "ablation"),
            success=result.get("success", result.get("pooled_success")),
            columns=cols,
        )
    return exported


def tabulate(kind, info, traces):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    for panel, meta in info.items():
        for tag, c in meta["columns"].items():
            seed = c["seed"]
            folder = traces / METHODS[kind] / panel / tag
            output = []
            for shape in PANELS[panel]:
                path = folder / (shape_folder(shape) + ".jsonl")
                times, metrics = decode(path)
                verify(metrics == c["traces"][shape], path)
                output.extend(times)
            for k, v in zip(labels(panel, seed), output, strict=True):
                writer.writerow([tag, *k, v])
    return stream.getvalue()


def selection(kind, cols, params):
    """Replay the log-spaced one-axis search including up to two outward shifts."""
    key = "ridge" if kind == "response" else "pred_lr"
    ratio = 10.0 if kind == "response" else 4.0
    center = 1.0 if kind == "response" else 0.002
    index = 0
    scored = {}
    for depth in range(3):
        grid = range(index - 1, index + 2)
        for i in grid:
            if i not in scored:
                c = cols[f"select{len(scored):02d}"]
                verify(
                    set(c["params"]) == {key}
                    and np.isclose(c["params"][key], center * ratio**i, rtol=1.0e-9, atol=1.0e-12),
                    "Different tuning axis",
                )
                scored[i] = c
        best = max(grid, key=lambda i: scored[i]["success"])
        if best == index or depth == 2:
            break
        index = best
    winner = max(scored.values(), key=lambda c: c["success"])
    verify(
        len(scored) == len(cols) - len(COHORTS) and winner["params"][key] == params[key],
        "Winner or selection cost changed",
    )
    return [
        {
            "params": c["params"],
            "hits": round(c["n"] * c["success"]),
            "n": c["n"],
            "wall_seconds": c["wall_seconds"],
        }
        for c in scored.values()
    ]


def decode_first(kind, info, table):
    raw = csv.reader(io.StringIO(table))
    verify(next(raw) == COLUMNS, "Unexpected fields")
    verify(tuple(info) == tuple(panels(kind)), "Missing setting")
    result = {}
    selections = {}
    for panel, meta in info.items():
        cols = meta["columns"]
        shape_count = len(PANELS[panel])
        tuning = 0 if panel == "pushobj_shift" else meta["selection_cost_columns"]
        verify(
            list(cols)
            == [*(f"select{i:02d}" for i in range(tuning)), *(f"test{k}" for k in COHORTS)],
            "Invalid selection/test split",
        )
        params = meta["params"]
        if kind != "response":
            expected = dict(
                pred_lr=params["pred_lr"],
                mix=0.0 if kind == "control" else 0.8,
                steps=5,
                horizon=5,
                memory=6,
            )
            verify(params == expected, "Bridge options")
        else:
            verify(set(params) == {"ridge"}, "Response options")
        if kind in ("chart", "delta"):
            verify(
                params["pred_lr"] == 0.002
                and meta["selection_cost_columns"] == 0
                and meta["selection_cost_basis"] == "authored",
                f"Only the fixed {kind.title()} configuration is allowed",
            )
        elif tuning:
            verify(meta["selection_cost_basis"] == "selected", "Selection")
            selections[panel] = selection(kind, cols, params)
        elif kind == "control":
            source = read(HERE / "bridge-panels.json")["pushobj_shift"]
            verify(dict(params, mix=0.8) == source["params"], "Control differs in more than mix")
        else:
            verify(
                meta["selection_cost_basis"] == "inherited"
                and params == info["pushobj"]["params"]
                and meta["selection_cost_columns"] == info["pushobj"]["selection_cost_columns"],
                "Selection must be inherited unchanged",
            )
        hits = {}
        for tag, c in cols.items():
            test = tag.startswith("test")
            seed = int(tag[4:]) if test else 0
            cohort = tag if test else "selection"
            expected_tag = METHODS[kind] if test else f"{METHODS[kind]}/{tag}"
            verify(
                c["setting"] == panel and c["cohort"] == cohort and c["tag"] == expected_tag,
                "Column identity",
            )
            verify(
                c["seed"] == seed
                and c["complete"]
                and not c["failures"]
                and c["n_evals"] == 50
                and c["n"] == 50 * shape_count
                and c["wall_seconds"] > 0,
                "Incomplete column",
            )
            if test:
                verify(c["params"] == params, "Changed test parameters")
            local = {s: [] for s in PANELS[panel]}
            for k in labels(panel, seed):
                r = next(raw)
                verify(len(r) == len(COLUMNS) and r[:-1] == [tag, *map(str, k)], "Misaligned task")
                first = int(r[-1])
                verify(first in range(0, 101, 5), "Invalid first hit")
                local[k[1]].append(first > 0)
                if test:
                    hits[k] = first
            for s, events in local.items():
                verify(
                    len(events) == 50
                    and c["traces"][s]["replans"] == 1000
                    and abs(np.mean(events) - c["success_by_shape"][s]) < 1.0e-10,
                    "Shape count",
                )
            verify(abs(np.mean(list(local.values())) - c["success"]) < 1.0e-10, "Column count")
        first = np.array([hits[k] for k in cases(panel)], dtype=int)
        verify(abs((first > 0).mean() - meta["success"]) < 1.0e-10, "Pooled count")
        result[panel] = first
    verify(next(raw, None) is None, "Extra cases")
    return result, selections


def extra_comparison(panel, a, b):
    rows = cases(panel)
    groups = np.array([k[1] for k in rows])
    episodes = np.array([k[5] for k in rows])
    shared = np.array([k[7] for k in rows], bool)
    delta = (a > 0).astype(float) - (b > 0)

    def one(keep):
        record = clustered(episodes, delta[:, None], groups, keep)[0]
        change = delta[keep]
        return dict(
            **record,
            cases_higher=int((change > 0).sum()),
            cases_lower=int((change < 0).sum()),
            cases_equal=int((change == 0).sum()),
        )

    result = one(np.ones_like(shared))
    if panel != "pushobj_shift":
        result["excluding_selection_episodes"] = one(~shared)
    return result


def records(kind):
    return read(HERE / f"{kind}-panels.json"), (HERE / f"{kind}-first.csv").read_text()


def analyze(kind, info, table):
    identity = check()
    first, tuning = decode_first(kind, info, table)
    other = {}
    if kind in ("bridge", "chart", "delta"):
        other, _ = decode_first("response", *records("response"))
    if kind in ("chart", "delta"):
        bridge, _ = decode_first("bridge", *records("bridge"))
    if kind == "delta":
        chart, _ = decode_first("chart", *records("chart"))
    if kind == "control":
        other, _ = decode_first("bridge", *records("bridge"))
    stats = {}
    for panel, v in first.items():
        report = compare(panel, v[:, None])
        if kind in ("bridge", "chart", "delta"):
            report["against_response"] = extra_comparison(panel, v, other[panel])
            if kind in ("chart", "delta"):
                report["against_bridge"] = extra_comparison(panel, v, bridge[panel])
            if kind == "delta":
                report["against_chart"] = extra_comparison(panel, v, chart[panel])
        elif kind == "control":
            report["bridge_minus_control"] = extra_comparison(panel, other[panel], v)
        test = [info[panel]["columns"][f"test{s}"] for s in COHORTS]
        metrics = [row for c in test for row in c["traces"].values()]
        report["test_cost"] = dict(
            wall_seconds=num(sum(c["wall_seconds"] for c in test)),
            planner_seconds=num(sum(r["batch_planner_s"] for r in metrics)),
            adaptation_seconds=num(sum(r["batch_adapt_s"] for r in metrics)),
            max_adapter_mb=max(r["peak_mb"] for r in metrics),
            batch_calls=len(metrics) * 20,
        )
        stats[panel] = report
    return dict(
        name=METHODS[kind],
        benchmark=identity["benchmark"],
        isolated=False,
        selection=tuning,
        test=stats,
    )


def run(kind, collect=None, traces=None, write=False, out=None):
    directory = HERE
    destination = STORE
    if out is not None:
        verify(collect is not None and not out.exists(), "Use --collect with a new output folder")
        write = True
        directory = out
        destination = out / "logs"
    if collect:
        verify(write and traces is None, "Collection requires --write or --out")
        verify(not (directory / f"{kind}-panels.json").exists(), "Output already exists")
        info = extract(kind, collect, destination)
        traces = destination
    else:
        info, _ = records(kind)
    if traces is None:
        _, table = records(kind)
    else:
        table = tabulate(kind, info, traces)
    if not write:
        manifest = read(HERE.parent / "artifacts" / f"paar-{kind}.json")["files"]
        expected = {}
        for panel, spec in info.items():
            for tag, column in spec["columns"].items():
                for shape, metrics in column["traces"].items():
                    path = STORE / METHODS[kind] / panel / tag / (shape_folder(shape) + ".jsonl")
                    expected[str(path)] = metrics["sha256"]
        verify(expected == {k: v["sha256"] for k, v in manifest.items()}, "Trace identity")
    result = analyze(kind, info, table)
    for suffix, content in (
        ("panels.json", text(info)),
        ("first.csv", table),
        ("results.json", text(result)),
    ):
        path = directory / f"{kind}-{suffix}"
        if write:
            with path.open("x") as f:
                f.write(content)
        else:
            verify(path.read_text() == content, path)
    for name, row in result["test"].items():
        print(kind, name, row["all"]["hits"], row["all"]["n"], row["paired"]["frozen"]["change_pp"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=list(METHODS))
    parser.add_argument(
        "--collect",
        nargs="?",
        const=ROOT,
        type=Path,
        help="Optional path to the original PAARBench checkout",
    )
    parser.add_argument(
        "--traces", type=Path, help="Regrade numeric records under results/paarbench"
    )
    parser.add_argument("--write", action="store_true", help="Export new compact records")
    parser.add_argument("--out", type=Path, help="New destination for a fresh evaluation")
    run(**vars(parser.parse_args()))
