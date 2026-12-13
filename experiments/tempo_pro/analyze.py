"""Reconstruct public Push-T Pro scores and paired 25-command effects offline."""

from __future__ import annotations

import argparse
import csv
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiments.tempo.statistics import intervals
from experiments.transfer.design import SEEDS
from experiments.transfer.records import read, require, sha

from .design import ARMS, CAPS, COUNT, LOCK, PRO, ROOT, SPLITS, STEPS, TRACES, configuration, key
from .run import command, score_checks, validate

REGISTERED = "732f1d97ac6ee19d95bab20776a770374b7208f253e8f5eaa6b907e1449b3bb0"
HISTORICAL = "earlier_pro"
RESAMPLES = 50000
RNG = 81393
FILES = ("audit.json", "grade.jsonl", "run.json", "trace.npz")


def record(folder):
    return dict(
        audit=read(folder / "audit.json"),
        run=read(folder / "run.json"),
        grade=read(folder / "grade.jsonl"),
        hashes={name: sha(folder / name) for name in FILES},
    )


def grade(errors):
    """Recompute first completed holds from post-step distance and angle records."""
    require(
        errors.ndim == 3 and errors.shape[-1] == 2 and errors.shape[0] >= 10, "Trace dimensions"
    )
    ok = (errors[..., 0] <= 20.0) & (errors[..., 1] <= np.deg2rad(20.0).astype(np.float32))
    streak = np.lib.stride_tricks.sliding_window_view(ok, 10, axis=0).all(-1)
    return np.where(streak.any(0), streak.argmax(0) + 10, -1)


def trace(path, audit, shared):
    with np.load(path, allow_pickle=False) as f:
        x = dict(f)
    validate(x)
    for field in ("start_digest", "goal_digest", "matrix", "fit", "geometry", "goal"):
        require(np.array_equal(shared.setdefault(field, x[field]), x[field]), f"Different {field}")
    for k in ("start", "goal"):
        require(audit["initial"][k] == x[k + "_digest"].tobytes().hex(), "Digest")
    obs = x["records"]
    require(
        np.array_equal(shared.setdefault("initial", obs[0, :, :15]), obs[0, :, :15]),
        "Initial RGB state",
    )
    post = x["states"]
    require(post.shape == (audit["steps"], COUNT, 11) and len(obs) == len(post), "Length")
    require((post[:, :, 9:] >= 0).all(), "Negative residual")
    hold = grade(post[:, :, 9:])
    require(np.array_equal(x["at"], hold) and hold.tolist() == audit["at"], "Trace grades")
    live = (hold[None] < 0) | (np.arange(len(obs))[:, None] < hold[None])
    expected = np.where(live[:, :, None], obs[:, :, 15:17], 0.0)
    require(np.array_equal(post[:, :, :2], expected), "Executed commands differ from proposals")
    return hold


def history(split, seed):
    tag = f"{'test' if split == 'test' else 'trim'}{seed}"
    folder = PRO.parent / split
    old = read(folder / f"{tag}_audit.json")
    require(
        old["result_sha"] == sha(folder / f"{tag}.jsonl") and old["redone"], "Historical receipt"
    )
    require(old["score"]["task_set"] == SPLITS[split], "Historical tasks")
    return np.array(old["at"], dtype=int)


def validate_row(r, split, seed, arm, when, archive):
    a = r["audit"]
    args = r["run"]
    score = r["grade"]
    name = key(split, seed, arm)
    folder = TRACES / name
    require(
        a["key"] == args["key"] == name and a["registry"] == args["lock"] == REGISTERED, "Registry"
    )
    require(a["replayed"] is True and set(r["hashes"]) == set(FILES), "Evidence")
    require(args["command"] == command(split, seed, arm, folder), "Arguments")
    require(score["policy_arg"] == f"{arm},{seed},{folder}/stream.bin", "Declaration")
    score_checks(score, split)
    require(
        when < datetime.fromisoformat(args["began"])
        and when < datetime.fromisoformat(score["when"]),
        "Registration must precede grading",
    )
    for field, f in (("grade", "grade.jsonl"), ("trace", "trace.npz"), ("run", "run.json")):
        require(r["hashes"][f] == a[field], "Receipt hashes")
    if archive is not None:
        for f, digest in r["hashes"].items():
            require(archive[str(folder / f)]["sha256"] == digest, "Archive identity")
    at = np.asarray(a["at"])
    require(
        at.shape == (COUNT,)
        and at.dtype.kind == "i"
        and np.all((at == -1) | ((at >= 10) & (at <= STEPS))),
        "Impossible first hold",
    )
    require(a["steps"] == (int(at.max()) if (at > 0).all() else STEPS), "Wrong stopping step")
    hits = at[at > 0]
    median = None if not len(hits) else int(np.sort(hits)[(len(hits) - 1) // 2])
    require(
        score["solved"] == len(hits) / COUNT and score["steps_to_solve_median"] == median,
        "Different success or median",
    )
    return at


def one(at):
    success = at[at > 0]
    return dict(
        n=at.size,
        solved=len(success),
        median_lower=int(np.sort(success)[(len(success) - 1) // 2]) if len(success) else None,
        latest=int(success.max()) if len(success) else None,
        by_cap={str(k): int(((at > 0) & (at <= k)).sum()) for k in CAPS},
    )


def compare(at):
    y = {name: ((v > 0) & (v <= 25)).astype(float) for name, v in at.items()}
    result = {}
    columns = []
    for arm in ARMS:
        if arm == "tempo":
            continue
        delta = y["tempo"] - y[arm]
        for fit, values in [
            *((str(s), v) for s, v in zip(SEEDS, delta.T, strict=True)),
            ("mean", delta.mean(1)),
        ]:
            columns.append(100 * values)
            result[f"tempo__{arm}__{fit}"] = dict(
                difference_pp=round(float(values.mean() * 100), 7),
                tasks_higher=int((values > 0).sum()),
                tasks_lower=int((values < 0).sum()),
                tasks_equal=int((values == 0).sum()),
            )
    ci = intervals(np.stack(columns, 1), [0.95] * len(columns), draws=RESAMPLES, seed=RNG)
    for limits, row in zip(ci, result.values(), strict=True):
        row["interval95_pp"] = limits
    return result


def check(traces=None, out=None):
    require(sha(LOCK) == REGISTERED, "Registration changed")
    spec = read(LOCK)
    time = datetime.fromisoformat(spec.pop("utc"))
    require(configuration() == spec, "Changed configuration")
    manifest = None
    if out is None:
        manifest = read(ROOT.parent / "artifacts/tempo-pro.json")["files"]
        require(len(manifest) == len(SPLITS) * len(SEEDS) * len(ARMS) * len(FILES), "Trace count")
    else:
        require(traces is not None and not out.exists(), "Export requires traces and a new folder")
    logs = {} if traces is not None else read(ROOT / "runs.json")
    keys = set()
    if traces is not None:
        require(
            {f.name for f in traces.iterdir() if f.is_dir()}
            == {key(s, z, m) for s in SPLITS for z in SEEDS for m in ARMS},
            "Run grid",
        )
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["split", "task", "fit", HISTORICAL, *ARMS])
    stats = {}
    for split in SPLITS:
        shared = {}
        hits = {name: np.empty((COUNT, len(SEEDS)), dtype=int) for name in (HISTORICAL, *ARMS)}
        for j, seed in enumerate(SEEDS):
            hits[HISTORICAL][:, j] = history(split, seed)
            for name in ARMS:
                tag = key(split, seed, name)
                keys.add(tag)
                if traces is not None:
                    logs[tag] = record(traces / tag)
                    trace(traces / tag / "trace.npz", logs[tag]["audit"], shared)
                r = logs[tag]
                digests = r["audit"]["initial"]
                require(shared.setdefault("images", digests) == digests, "Image hashes differ")
                hits[name][:, j] = validate_row(r, split, seed, name, time, manifest)
        for t in range(COUNT):
            for j, seed in enumerate(SEEDS):
                writer.writerow([split, t, seed, *[v[t, j] for v in hits.values()]])
        measurements = {}
        for name, v in hits.items():
            measurements[name] = dict(
                pooled=one(v), fits={str(s): one(arr) for s, arr in zip(SEEDS, v.T, strict=True)}
            )
        stats[split] = dict(holds=measurements, paired_25=compare(hits))
    require(set(logs) == keys, "Unexpected receipt")
    if out is not None:
        out.mkdir(parents=True)
    for name, data in (
        ("runs.json", logs),
        ("first.csv", stream.getvalue()),
        ("summary.json", stats),
    ):
        contents = (
            data if isinstance(data, str) else json.dumps(data, allow_nan=False, indent=2) + "\n"
        )
        if out is not None:
            (out / name).write_text(contents)
        else:
            require((ROOT / name).read_text() == contents, f"Different results for {name}")
    for split, row in stats.items():
        print(
            split,
            {
                k: (v["pooled"]["by_cap"]["25"], v["pooled"]["solved"])
                for k, v in row["holds"].items()
            },
        )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path)
    p.add_argument("--out", type=Path)
    check(**vars(p.parse_args()))
