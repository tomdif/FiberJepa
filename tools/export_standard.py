"""Check original trial logs and export the compact, paired first-hit tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from tools.check_standard import IDS, METHODS, ROOT, SIZES, columns, draws, summarize, tasks

MAIN = dict(tworoom="fiber", reacher="land", cube="fiber", pusht="covered")
MODEL = dict(tworoom="room", reacher="reach", cube="neural_cube", pusht="push")
NATIVE = {**MAIN, "reacher": "fiber"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_path(panel, task, column, ev):
    if panel == "native":
        policy = column.replace("fiber_", NATIVE[task] + "_")
        return Path(f"results/native/{task}/{policy}_d25_b50_n50_e{ev}.json")
    if panel == "official":
        policy = column.replace("fiber_", MAIN[task] + "_")
        if policy == "lewm":
            policy = "lewm_d25_b50"
    else:
        policy = column
    return Path(f"results/{task}/{policy}_{panel}_e{ev}.json")


def inspect_run(root, panel, task, column, ev, manifest):
    relative = source_path(panel, task, column, ev)
    path = root / relative
    record = json.loads(path.read_text())
    policy = record["policy"]
    rows = record["outcomes"]
    expect_history = panel != "native" and column != "lewm"
    assert record["history"] == expect_history, path
    assert record["n"] == len(rows) == SIZES[panel]
    assert (record["split"], record["task"], record["eval_seed"]) == (panel, task, ev)
    assert record["offset"] == record["commit"] == 25 and record["budget"] == 50
    if column != "lewm":
        seed = int(column.rsplit("_s", 1)[-1])
        assert policy["seed"] == seed
        if column.startswith("intact_"):
            assert policy["model"] == "INTACT Direct E1 reproduction"
            assert 0 <= policy["adapter_error"]["max_abs"] <= 1e-3
        else:
            assert policy["ckpt"] == digest(root / f"models/{MODEL[task]}_{seed}.pt")
            if task == "pusht":
                assert policy["flow_ckpt"] == digest(root / f"models/path_{seed}.pt")
                assert policy["edge_sha"] == digest(root / "models/edge_prior.npz")
                if "bridge" not in column:
                    name = "contact_control" if "control" in column else "contact"
                    assert policy["contact"] == digest(root / f"models/{name}_{seed}.pt")
                    assert policy["direct"] and policy["weight"] == 0 and policy["hidden"] is None
    else:
        assert policy["model"] == "LeWM" and policy["seed"] == ev
    assert re.fullmatch("[0-9a-f]{64}", policy["ckpt"])
    ids, hits = [], []
    checked = 0
    for row in rows:
        ids.append((task, ev, row["row"], row["episode"], row["start"]))
        step = row["first_hit"]
        assert type(step) is int and 0 <= step <= 50 and row["success"] == (step > 0)
        hits.append(step)
        if panel != "native":
            assert re.fullmatch("[0-9a-f]{64}", row["actions_sha256"])
        if "actions" in row:
            active = np.asarray(row["actions"], dtype="<f4")
            assert active.shape == (step or 50, 5 if task == "cube" else 2)
            assert np.isfinite(active).all()
            seq = np.zeros((50, active.shape[1]), dtype="<f4")
            seq[: len(active)] = active
            assert hashlib.sha256(seq.tobytes()).hexdigest() == row["actions_sha256"]
            checked += 1
    assert sum(step > 0 for step in hits) == record["successes"]
    assert math.isclose(record["success"], 100 * record["successes"] / len(rows), abs_tol=1e-5)
    assert math.isclose(
        record["first_plan"], 100 * sum(0 < step <= 25 for step in hits) / len(rows), abs_tol=1e-5
    )
    assert math.isclose(
        record["mean_actions"], sum(step or 50 for step in hits) / len(rows), abs_tol=1e-5
    )
    manifest[str(relative)] = {
        "source_sha256": digest(path),
        "checkpoint_sha256": policy["ckpt"],
        "history_available": expect_history,
        "actions_rehashed": checked,
        "n": len(rows),
    }
    return ids, hits


def export(root, folder):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for panel, methods in METHODS.items():
        variants = [c for m in methods for c in columns(m)]
        with (folder / f"{panel}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(IDS + variants)
            for task in tasks(panel):
                for ev in draws(panel):
                    runs = [inspect_run(root, panel, task, c, ev, manifest) for c in variants]
                    starts = runs[0][0]
                    assert all(ids == starts for ids, _ in runs), (task, ev)
                    for i, key in enumerate(starts):
                        writer.writerow([*key, *(hits[i] for _, hits in runs)])
    for name, body in [("sources", manifest), ("summary", summarize(folder))]:
        (folder / f"{name}.json").write_text(json.dumps(body, indent=2, allow_nan=False) + "\n")
    print(
        f"Verified {len(manifest)} run files, including "
        f"{sum(x['actions_rehashed'] for x in manifest.values())} stored command arrays."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions to audit raw records.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    export(args.source, args.out)
