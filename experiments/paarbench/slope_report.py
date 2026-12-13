"""Check the fixed Slope and Continued runs and compare matched source episodes."""

from __future__ import annotations

import argparse
import csv
import io
import shutil
from pathlib import Path

import numpy as np

from .analyze_adapters import (
    COLUMNS,
    NUMERIC,
    ORDER,
    STORE,
    decode,
    decode_first,
    extra_comparison,
    labels,
    read,
    records,
    shape_folder,
    text,
)
from .paired import clustered, compare, num
from .references import COHORTS, HERE, PANELS, ROOT, cases, verify
from .registry import check, sha
from .slope_control import CONTROL, PARAMS, PARENT, TASK
from .switches import paired

METHODS = {"slope": PARENT, "continued": CONTROL}
SETTINGS = {"slope": ORDER, "continued": (TASK,)}


def collect(kind, source, dest):
    """Export numeric replan records and execution metadata, without local paths."""
    method = METHODS[kind]
    control = kind == "continued"
    info = {}
    for panel in SETTINGS[kind]:
        summary = source / "results" / method / (panel + ".json")
        result = read(summary)
        verify(
            result["setting"] == panel
            and result["method"] == PARENT
            and result["submission"] is (not control),
            "Report identity",
        )
        if control:
            verify(result["tag"] == CONTROL, "Control")
        else:
            verify(
                result["complete"]
                and result["n"] == len(cases(panel))
                and result["episode_isolated"] is False
                and result["selection_cost_columns"] == 0
                and result["selection_cost_basis"] == "authored"
                and result["selection_cohort_seed"] == 0,
                "Authored configuration only",
            )
        cols = result["cohorts" if control else "test_cohorts"]
        verify(set(cols) == {f"test{s}" for s in COHORTS}, "Cohorts")
        items = {}
        for seed in COHORTS:
            tag = f"test{seed}"
            folder = source / "eval_outputs" / method / panel / tag
            path = folder / "column_summary.json"
            row = read(path)
            verify(row == cols[tag], "Wrong cohort")
            out = dest / method / panel / tag
            out.mkdir(parents=True, exist_ok=False)
            c = {k: row[k] for k in NUMERIC}
            c["sha256"] = sha(path)
            c["traces"] = {}
            for shape in PANELS[panel]:
                name = shape_folder(shape)
                f = out / (name + ".jsonl")
                shutil.copyfile(folder / name / "episodes.jsonl", f)
                _, c["traces"][shape] = decode(f)
            items[tag] = c
        info[panel] = dict(
            sha256=sha(summary),
            params=result["params"],
            success=result["pooled_success" if control else "success"],
            columns=items,
        )
    return info


def tabulate(kind, info, traces):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    for panel, meta in info.items():
        for tag, c in meta["columns"].items():
            times = []
            for shape in PANELS[panel]:
                p = traces / METHODS[kind] / panel / tag / (shape_folder(shape) + ".jsonl")
                hit, metrics = decode(p)
                verify(metrics == c["traces"][shape], p)
                times.extend(hit)
            for row, hit in zip(labels(panel, c["seed"]), times, strict=True):
                writer.writerow([tag, *row, hit])
    return stream.getvalue()


def validate(kind, info, table):
    raw = csv.reader(io.StringIO(table))
    verify(next(raw) == COLUMNS and tuple(info) == SETTINGS[kind], "Layout")
    first = {}
    params = dict(PARAMS, training_rule=kind)
    for panel, spec in info.items():
        verify(
            spec["params"] == params and list(spec["columns"]) == [f"test{k}" for k in COHORTS],
            "Changed objective or test schedule",
        )
        index = {}
        for seed in COHORTS:
            tag = f"test{seed}"
            col = spec["columns"][tag]
            verify(
                (col["setting"], col["seed"], col["tag"], col["cohort"], col["params"])
                == (panel, seed, METHODS[kind], tag, params),
                "Column identity",
            )
            verify(
                col["complete"]
                and not col["failures"]
                and col["wall_seconds"] > 0
                and col["n_evals"] == 50
                and col["n"] == len(PANELS[panel]) * 50,
                "Incomplete column",
            )
            by_shape = {name: [] for name in PANELS[panel]}
            verify(
                by_shape.keys() == col["traces"].keys() == col["success_by_shape"].keys(),
                "Unexpected shapes",
            )
            for k in labels(panel, seed):
                row = next(raw, [])
                verify(
                    len(row) == len(COLUMNS) and row[:-1] == [tag, *map(str, k)] and k not in index,
                    "Unpaired task",
                )
                hit = int(row[-1])
                verify(hit in range(0, 101, 5), "Checkpoint")
                index[k] = hit
                by_shape[k[1]].append(hit > 0)
            for name, hits in by_shape.items():
                verify(
                    len(hits) == 50
                    and col["traces"][name]["replans"] == 1000
                    and abs(np.mean(hits) - col["success_by_shape"][name]) < 1.0e-10,
                    "Shape count",
                )
            verify(abs(np.mean(list(by_shape.values())) - col["success"]) < 1.0e-10, "Cohort mean")
        first[panel] = np.asarray([index[k] for k in cases(panel)])
        verify(abs((first[panel] > 0).mean() - spec["success"]) < 1.0e-10, "Success")
    verify(next(raw, None) is None, "Extra case")
    return first


def sensitivity(a, b):
    """Keep one record per distinct source segment, then one per source video."""
    items = cases(TASK)
    shapes = np.array([x[1] for x in items])
    episodes = np.array([x[5] for x in items])
    change = (a > 0).astype(float) - (b > 0)
    results = {}
    for label, level in (("unique_segments", 7), ("unique_episodes", 6)):
        seen = set()
        keep = np.zeros(len(items), bool)
        for j, k in enumerate(items):
            group = (k[1], *k[5:level])
            if group not in seen:
                keep[j] = True
                seen.add(group)
        results[label] = dict(
            counts=paired(a[keep], b[keep], 100),
            **clustered(episodes, change[:, None], shapes, keep)[0],
        )
    return results


def summary(kind, info, arrays, refs):
    results = {}
    for panel, a in arrays.items():
        result = compare(panel, a[:, None])
        for name, parent in refs.items():
            if panel in parent:
                result["against_" + name] = extra_comparison(panel, a, parent[panel])
        if kind == "slope" and panel == TASK:
            result["deduplicated"] = sensitivity(a, refs["continued"][panel])
        cols = list(info[panel]["columns"].values())
        logs = [r for c in cols for r in c["traces"].values()]
        result["test_cost"] = dict(
            wall_seconds=num(sum(c["wall_seconds"] for c in cols)),
            planner_seconds=num(sum(r["batch_planner_s"] for r in logs)),
            adaptation_seconds=num(sum(r["batch_adapt_s"] for r in logs)),
            max_adapter_mb=max(r["peak_mb"] for r in logs),
            batch_calls=20 * len(logs),
        )
        results[panel] = result
    return dict(
        name=METHODS[kind],
        benchmark=check()["benchmark"],
        isolated=False,
        selection={},
        test=results,
    )


def changes(now, refs):
    stream = io.StringIO()
    writer = None
    for panel, a in now.items():
        shapes = np.array([k[1] for k in cases(panel)])
        for name in ("continued", "delta"):
            if panel not in refs[name]:
                continue
            b = refs[name][panel]
            for label in ("all", *PANELS[panel]):
                keep = np.ones(len(a), bool) if label == "all" else shapes == label
                for t in range(5, 101, 5):
                    row = dict(
                        adapter="slope",
                        previous_adapter=name,
                        setting=panel,
                        shape=label,
                        cap=t,
                        **paired(a[keep], b[keep], t),
                    )
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
    return stream.getvalue()


def run(source=None, traces=None, out=None):
    verify(
        (not source and not out) or (source and out and not traces and not out.exists()),
        "Use --collect and a new --out directory together",
    )
    if source:
        traces = out / "logs"
    refs = {k: decode_first(k, *records(k))[0] for k in ("response", "bridge", "chart", "delta")}
    files = {}
    digests = {}
    for kind in ("continued", "slope"):
        if source:
            info = collect(kind, source, traces)
        else:
            info, table = records(kind)
        if traces:
            table = tabulate(kind, info, traces)
        arrays = validate(kind, info, table)
        for panel, spec in info.items():
            for tag, col in spec["columns"].items():
                for name, metrics in col["traces"].items():
                    p = STORE / METHODS[kind] / panel / tag / (shape_folder(name) + ".jsonl")
                    digests[str(p)] = metrics["sha256"]
        result = summary(kind, info, arrays, refs)
        if kind == "continued":
            refs[kind] = arrays
        else:
            print("Slope minus Continued", result["test"][TASK]["against_continued"])
            files["slope-switches.csv"] = changes(arrays, refs)
        files[f"{kind}-panels.json"] = text(info)
        files[f"{kind}-first.csv"] = table
        files[f"{kind}-results.json"] = text(result)
    if not source:
        manifest = read(HERE.parent / "artifacts/paar-slope.json")["files"]
        verify(digests == {k: v["sha256"] for k, v in manifest.items()}, "Unexpected traces")
    for path, data in files.items():
        if out:
            with (out / path).open("x") as f:
                f.write(data)
        else:
            verify((HERE / path).read_text() == data, path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--collect", nargs="?", type=Path, const=ROOT)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--traces", type=Path)
    opts = cli.parse_args()
    run(opts.collect, opts.traces, opts.out)
