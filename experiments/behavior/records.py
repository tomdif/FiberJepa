"""Check evaluator scores, config, initial observation hashes and proposed commands.

No simulator, assets, torch installation or network access is required.
Training development records are kept separate from the public comparison.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from .public import BASE, CHUNK, LOCK, ORDERS, PARTS, TASK, arguments, declaration, digest, require

TRAIN = BASE / "training.json"
ROOT = Path("results/behavior-public")
LOCK_HASH = "389bf07751f75f0dba755c1a522575ed938242b971544260116ddc0071c226ae"
DISTANCE = ("base", "left", "right")
PHASES = ("search", "approach", "reach", "withdraw", "hold")
VARIANTS = ("fiber", "linear", "direct")
TIMEOUT = "group_time_budget_exceeded"


def read(path):
    return json.loads(path.read_text())


def positive(x):
    return type(x) in (int, float) and x >= 0 and math.isfinite(x)


def measure(score):
    """Flatten one numeric evaluation record without interpreting normalized units."""
    require(score["task"] == TASK, "Different task")
    t = score["time"]
    steps = score["steps"]
    require(type(steps) is int and 0 < steps == t["simulator_steps"], "Step count")
    require(math.isclose(steps / 30, t["simulator_time"], abs_tol=1e-8), "30 Hz timing")
    q = score["q_score"]["final"]
    require(positive(q) and q <= 1 and type(score["success"]) is bool, "Success metrics")
    reason = score.get("failure_reason", "")
    require(isinstance(reason, str) and (not reason or not score["success"]), "Failure metadata")
    d = {}
    for prefix in ("", "normalized_"):
        x = score[prefix + "agent_distance"]
        require(set(x) == set(DISTANCE) and all(positive(v) for v in x.values()), "Travel")
        d.update({prefix + k: x[k] for k in DISTANCE})
    require(positive(t["normalized_time"]), "Normalized time")
    return dict(
        instance=score["instance_id"],
        rollout=score["rollout_id"],
        success=int(score["success"]),
        q=q,
        steps=steps,
        seconds=t["simulator_time"],
        normalized_time=t["normalized_time"],
        **d,
        reason=reason,
    )


def training(source):
    """Check the original two-space JSON serialization for each stored training score."""
    require(list(source) == list("ABCDEFGHIJKLMN"), "Expected all 14 pilots")
    attempts = []
    for name, spec in source.items():
        ids = spec["indices"]
        require(len(ids) == len(set(ids)) and max(ids) < 200 and min(ids) >= 0, "Training indices")
        planned = [(i, j) for j in range(spec["rollouts"]) for i in ids]
        rows = {}
        for r in spec["scores"]:
            body = json.dumps(r["record"], allow_nan=False, indent=2).encode()
            require(hashlib.sha256(body).hexdigest() == r["sha256"], "Changed training metric")
            row = measure(r["record"])
            pair = row["instance"], row["rollout"]
            require(row["steps"] <= spec["max_steps"] + 1, "Training stop")
            require(pair not in rows, "Duplicate training attempt")
            rows[pair] = dict(pilot=name, limit=spec["max_steps"], **row)
        require(set(rows) == set(planned), "Missing training attempts")
        attempts.extend(rows[k] for k in planned)
    return attempts


def deltas(rows, left, right):
    """Pair by the public task index. Different simulator starts remain visible."""
    a, b = [
        sorted((x for x in rows if x["policy"] == p), key=lambda x: x["instance"])
        for p in (left, right)
    ]
    for panel in (a, b):
        require([r["instance"] for r in panel] == list(range(301, 311)), "Unpaired public test")
    change = Counter(i["success"] - j["success"] for i, j in zip(a, b, strict=True))
    return dict(
        gains=change[1],
        losses=change[-1],
        ties=change[0],
        identical_initial_hash=sum(
            i["initial_hash"] == j["initial_hash"] for i, j in zip(a, b, strict=True)
        ),
    )


def proposals(seq, steps):
    """Count chunks requested before termination. Do not infer which actions took effect."""
    active = []
    previous = 0
    for j, a in enumerate(seq):
        require(a["before"] == CHUNK * j and a["phase"] in PHASES, "Proposal order")
        require(bool(re.fullmatch("[0-9a-f]{64}", a["frame"])), "Observation hash")
        require(previous <= a["attempts"] <= previous + 1 and a["attempts"] <= 2, "Reach sequence")
        previous = a["attempts"]
        require(a["alignment"] is None or math.isfinite(a["alignment"]), "Alignment")
        actions = a["actions"]
        require(
            len(actions) == CHUNK
            and all(len(u) == 23 and all(math.isfinite(y) for y in u) for u in actions),
            "Commands",
        )
        if a["before"] < steps:
            active.append(a)
    require(len(active) == (steps + CHUNK - 1) // CHUNK, "Missing proposed actions")
    reached = [a for a in active if a["attempts"] > 0]
    return dict(
        initial_hash=seq[0]["frame"],
        chunks=len(active),
        later_chunks=len(seq) - len(active),
        reached=int(bool(reached)),
        first_reach_before=reached[0]["before"] if reached else -1,
        attempts=active[-1]["attempts"],
        last_phase=active[-1]["phase"],
        detours=active[-1]["detours"],
    )


def group(root, key):
    folder = root / key
    pair = key.split("_")
    planner, part = pair
    receipt = read(folder / "complete.json")
    start = read(folder / "invocation.json")
    for entry in (start, receipt):
        require(entry["key"] == key and entry["lock"] == LOCK_HASH, "Run lock")
    beginning = datetime.fromisoformat(start["utc"])
    end = datetime.fromisoformat(receipt["utc"])
    require(end > beginning, "Clock order")
    port = int(start["policy"][-1])
    require(
        arguments(key, port) == (start["policy"], start["evaluator"]), "Unexpected runner arguments"
    )
    ids = [301 + i for i in PARTS[part]]
    names = [f"scores/json/{TASK}_{i}_0.json" for i in ids]
    require(
        set(receipt["files"]) == {"invocation.json", "proposals.jsonl", *names},
        "Incomplete receipt",
    )
    require(
        {p.name for p in (folder / "scores/json").glob("*.json")} == {Path(p).name for p in names},
        "Unexpected scores",
    )
    for name, h in receipt["files"].items():
        require(digest(folder / name) == h, "Changed " + name)
    audit = [json.loads(line) for line in (folder / "proposals.jsonl").read_text().splitlines()]
    require(all(len(q) == len(ids) for q in audit), "Parallel environments")
    rows = []
    for j, name in enumerate(names):
        m = measure(read(folder / name))
        require((m["instance"], m["rollout"]) == (ids[j], 0), "Wrong public case")
        stats = proposals([q[j] for q in audit], m["steps"])
        rows.append(dict(policy=planner, group=key, **m, **stats))
    return beginning, end, rows


def collect(root=ROOT):
    require(
        digest(LOCK) == LOCK_HASH and read(LOCK)["design"] == declaration(),
        "Public protocol changed",
    )
    previous = None
    rows = []
    for k in ORDERS:
        start, stop, batch = group(root, k)
        require(previous is None or previous <= start, "Group order")
        previous = stop
        rows.extend(batch)
    return rows


def summary(rows):
    totals = {}
    for policy in VARIANTS:
        data = [r for r in rows if r["policy"] == policy]
        totals[policy] = dict(
            success=sum(r["success"] for r in data),
            trials=len(data),
            mean_final_q=math.fsum(r["q"] for r in data) / len(data),
            proposed_reach=sum(r["reached"] for r in data),
            mean_steps=math.fsum(r["steps"] for r in data) / len(data),
            group_timeout=sum(r["reason"] == TIMEOUT for r in data),
        )
    return dict(by_policy=totals, fiber_minus={p: deltas(rows, "fiber", p) for p in VARIANTS[1:]})


def table(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=["training", "public"])
    cli.add_argument("--root", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()

    def emit(filename, text):
        f = BASE / filename
        if args.write:
            f.write_text(text)
        else:
            require(f.read_text() == text, filename + " changed")

    if args.panel == "training":
        rows = training(read(TRAIN))
        require(len(rows) == 70, "Training count")
        emit("training.csv", table(rows))
        print(
            len(rows),
            "development attempts,",
            sum(r["reason"] == TIMEOUT for r in rows),
            "group timeouts",
        )
        return
    if args.root is None:
        require(not args.write, "Specify --root to generate tables")
        with (BASE / "public.csv").open() as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for key in ("success", "instance", "rollout", "steps", "reached"):
                r[key] = int(r[key])
            r["q"] = float(r["q"])
    else:
        rows = collect(args.root)
        emit("public.csv", table(rows))
    result = json.dumps(summary(rows), indent=2, allow_nan=False) + "\n"
    emit("public.json", result)
    print(result, end="")


if __name__ == "__main__":
    main()
