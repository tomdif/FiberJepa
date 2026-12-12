"""Task-by-task audit of restricted CLEAR training, commands and v1.0.0 reference rows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np

from experiments.transfer.records import read, require, sha

from .history import EVAL, LEVELS, SEEDS, TASKS, manifest_path, run_path

ROOT = Path("benchmarks/clear")
REF = "f47ec68cbf92b926e91aad35af00b22912b0095cdd7e265fafbe61918e49292e"
EVALUATOR = "7f617139af44b7858def19e02b55b48dc3892e3857d0253af90a4be3624d4907"
SOURCES = "c665a1878381913225d36e46d3bcb7c98629dc6dd04e629ee11de20ba9baba00"
MODELS = {
    "pusht": ("PosteriorPush", "push"),
    "cube": ("NeuralFiber", "neural_cube"),
    "reacher": ("Coast", "reach"),
    "tworoom": ("Grid", "grid_tworoom"),
}
REFERENCES = {
    "lewm": "official",
    **{
        f"{a}_{s}": f"intact-single_task-{s}-{a}"
        for a in ("direct", "guarded_a")
        for s in (3072, 3073, 3074)
    },
}
HEADER = [
    "task",
    "level",
    "eval",
    "pair",
    "episode",
    "step",
    "row",
    *[f"hit_{s}" for s in SEEDS],
    *[f"sha_{s}" for s in SEEDS],
    *REFERENCES,
]
PANELS = list(itertools.product(TASKS, LEVELS, EVAL))


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def splits(root):
    archive = read("benchmarks/artifacts/clear-models.json")["files"]
    saved = {}
    for k, v in archive.items():
        p = root / k
        require(sha(p) == v["sha256"], f"Changed training file {k}")
        if p.suffix != ".json":
            continue
        d = read(p)
        tr = d["training"]
        excluded = set().union(*[set(ids) for ids in d["panels"].values()])
        require(excluded == set(d["excluded_ids"]) and excluded.isdisjoint(tr), "Overlap")
        require(
            excluded.isdisjoint(d["validation"]) and set(tr).isdisjoint(d["validation"]),
            "Validation overlap",
        )
        require(len(set(tr)) == len(tr) == d["initial_train"] - d["removed"], "Training count")
        require(digest(np.array(tr, dtype="<i8")) == d["training_sha"], "Training order")
        saved[p.name] = dict(
            count=len(tr),
            digest=d["training_sha"],
            split=sha(p),
            removed=d["removed"],
            excluded=len(excluded),
            panels=d["panels"],
        )
    require(len(saved) == 5, "Split count")
    return saved, archive


def identities(record, pair, idx):
    require(record["pair_index"] == idx == record["env"], "Task index")
    require(
        record["episode"] == pair["episode_id"] and record["start_step"] == pair["start_step"],
        "Task order",
    )


def validate_run(task, level, s, ev, r, manifest, panels, models):
    n = 100
    require(
        r["task"] == task and r["level"] == level and r["variant"] == "standard",
        "Unexpected condition",
    )
    require(
        r["train_seed"] == s and r["eval_seed"] == ev and r["n"] == n and r["mode"] == "manifest",
        "Seeds",
    )
    require(r["batch"] == 1 and r["commit"] == 25 and r["evaluator"] == EVALUATOR, "Runner")
    require(
        r["stable_worldmodel"] == "verified" and r["upstream"]["clear_lewm_digest"] == SOURCES,
        "Runtime",
    )
    require(
        r["protocol"] == manifest["protocol"]
        and r["dataset"] == manifest["dataset"]["fingerprint"],
        "Protocol",
    )
    h = r["history"]
    require(
        h["slots"] == 5
        and not h["current_dataset_row_action_used"]
        and not h["target_action_visible"],
        "History",
    )
    expected = {
        k: {x: v[x] for x in ("count", "split", "digest")}
        for k, v in panels.items()
        if k.startswith(task + "_")
    }
    require(r["training"] == expected, "Training sources")
    policy = r["policy"]
    tag, stem = MODELS[task]
    require(policy["model"] == tag and policy["seed"] == s, "Policy")
    files = {"ckpt": f"{stem}_{s}.pt"}
    if task == "pusht":
        files.update(flow_ckpt=f"path_{s}.pt", contact=f"contact_{s}.pt", edge_sha="edge_prior.npz")
    if task == "reacher":
        audit = r["terminated_gate"]
        require(
            policy["landing"] and audit["env_resets"] == n and all(audit["gate_at_evaluate_start"]),
            "Reset",
        )
        require(
            not any(
                audit[k] for k in ("dmc_autoreset_steps", "gate_missing_steps", "audit_errors")
            ),
            "Gate",
        )
    for k, f in files.items():
        require(models["models/restricted/models/" + f]["sha256"] == policy[k], "Checkpoint")
    holds = []
    memories = []
    require(len(r["outcomes"]) == n, "Trial count")
    for i, (o, p) in enumerate(zip(r["outcomes"], manifest["pairs"], strict=True)):
        identities(o, p, i)
        require(
            o["start_row"] == p["start_row"] and o["padded_slots"] == max(0, 5 - p["start_step"]),
            "Past",
        )
        h = o["first_hit"]
        require(0 <= h <= 50 and o["success"] == (h > 0), "Attainment")
        holds.append(h)
        a = np.asarray(o["actions"], dtype="<f4")
        require(
            a.shape == (h or 50, 5 if task == "cube" else 2) and np.max(np.abs(a)) <= 1.0, "Bounds"
        )
        require(digest(a) == o["actions_sha"], "Action bytes")
        if h > 25 or h == 0:
            memories.append(a[20:25])
        if task == "tworoom":
            route = r["routes"][i]
            require(
                route["env_index"] == i
                and route["route_valid"]
                and route["initial_state_clear"]
                and route["goal_state_clear"]
                and route["cross_room_goal"],
                "Invalid route",
            )
            require(len(route["positions"]) == (h or 50) + 1, "Position count")
            if h and level == "strict":
                require(
                    route["valid_room_crossings"] >= 1 and route["goal_side_reached"], "Crossing"
                )
    require(len(r["history_digests"]) == 1 + bool(memories), "Planning calls")
    if memories:
        require(digest(np.stack(memories)) == r["history_digests"][1], "Second-plan history")
    hit = np.array(holds)
    count = int((hit > 0).sum())
    require(count == r["successes"] and np.isclose(r["success"], count), "Success count")
    require(int(((hit > 0) & (hit <= 25)).sum()) == r["first_plan"], "First-plan count")
    require(np.isclose(r["mean_actions"], np.where(hit > 0, hit, 50).mean()), "Mean commands")


def tabulate(root, source, snapshot):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    panels, models = splits(root)
    provenance = dict(
        upstream_digest=SOURCES,
        evaluator=EVALUATOR,
        reference_sha=REF,
        manifests={},
        runs={},
        published={},
        splits={},
        sources={},
    )
    for name, split in panels.items():
        provenance["splits"][name] = {k: v for k, v in split.items() if k != "panels"}
    results = source / "results/v1.0.0"
    require(sha(results / "summary.json") == REF, "Different CLEAR reference summary")
    require(sha(snapshot / "scripts/clear_eval.py") == EVALUATOR, "Wrong source snapshot")
    for task, level, ev in PANELS:
        path = source / manifest_path(task, level, ev)
        m = read(path)
        tag = f"{task}_{level}_{ev}"
        require(
            m["task"] == task and m["seed"] == ev and m["protocol"]["name"] == level,
            "Wrong manifest",
        )
        ids = [p["episode_id"] for p in m["pairs"]]
        require(
            len(set(ids)) == len(ids) == 100 and not any(p["initial_success"] for p in m["pairs"]),
            "Panel",
        )
        for k, d in panels.items():
            if k.startswith(task + "_"):
                require(d["panels"]["clear_" + path.stem] == ids, "Exclusions")
        provenance["manifests"][tag] = dict(
            sha=sha(path), dataset=m["dataset"]["fingerprint"]["value"]
        )
        local = []
        initial = None
        for s in SEEDS:
            rel = run_path(task, level, s, ev)
            run = read(root / rel)
            require(run["manifest"] == sha(path), "Manifest digest")
            validate_run(task, level, s, ev, run, m, panels, models)
            if not provenance["sources"]:
                for f, h in run["sources"].items():
                    require(sha(snapshot / f) == h, f)
                for f, h in run["upstream"]["clear_lewm_files"].items():
                    require(sha(source / "clear_lewm" / f) == h, f)
                provenance["sources"] = run["sources"]
            require(run["sources"] == provenance["sources"], "Changed sources")
            if initial is None:
                initial = run["history_digests"][0]
            require(initial == run["history_digests"][0], "Initial history differs")
            provenance["runs"][str(rel)] = dict(sha=sha(root / rel), history=run["history_digests"])
            local.append(run["outcomes"])
        other = []
        for label, name in REFERENCES.items():
            path = results / "runs" / f"{name}-{task}-{level}-{ev}.json"
            ref = read(path)
            require(
                ref["manifest_sha256"] == provenance["manifests"][tag]["sha"], "Unpaired reference"
            )
            require(
                ref["action_history"]["slots"] == (0 if label == "lewm" else 5), "History condition"
            )
            for i, (r, p, h) in enumerate(
                zip(ref["episodes"], m["pairs"], ref["episode_successes"], strict=True)
            ):
                identities(r, p, i)
                require(r["success"] == h, "Reference count")
            provenance["published"][path.name] = sha(path)
            other.append(ref["episode_successes"])
        for i, p in enumerate(m["pairs"]):
            writer.writerow(
                [
                    task,
                    level,
                    ev,
                    i,
                    ids[i],
                    p["start_step"],
                    p["start_row"],
                    *[x[i]["first_hit"] for x in local],
                    *[x[i]["actions_sha"] for x in local],
                    *[int(x[i]) for x in other],
                ]
            )
    return out.getvalue(), provenance


def summary(text, meta):
    payload = read("benchmarks/artifacts/clear-runs.json")["files"]
    require(
        meta["evaluator"] == EVALUATOR
        and meta["upstream_digest"] == SOURCES
        and meta["reference_sha"] == REF,
        "Version",
    )
    require(
        len(meta["published"]) == 168 and len(meta["runs"]) == 72 and len(meta["manifests"]) == 24,
        "Run count",
    )
    for path, r in meta["runs"].items():
        require(payload[path]["sha256"] == r["sha"], "Result digest")
    reader = csv.reader(io.StringIO(text))
    require(next(reader) == HEADER, "Columns")
    report = {}
    for task, level in itertools.product(TASKS, LEVELS):
        hit = np.empty((3, 100, 3), dtype=int)
        ref = np.empty((3, 100, 7), dtype=int)
        episodes = set()
        pairs = set()
        for j, ev in enumerate(EVAL):
            within = set()
            for i in range(100):
                row = next(reader)
                require(
                    len(row) == len(HEADER) and row[:4] == [task, level, str(ev), str(i)], "Order"
                )
                ep, step, offset = map(int, row[4:7])
                require(min(ep, step, offset) >= 0 and ep not in within, "Episode sampling")
                within.add(ep)
                episodes.add(ep)
                pairs.add((ep, step))
                hit[j, i] = row[7:10]
                ref[j, i] = row[13:]
                require(
                    all(len(h) == 64 and len(bytes.fromhex(h)) == 32 for h in row[10:13]),
                    "Command digest",
                )
        require(
            hit.min() >= 0 and hit.max() <= 50 and set(np.unique(ref)) <= {0, 1}, "Invalid grade"
        )
        win = hit > 0

        def stats(values):
            fits = values.mean(axis=(0, 1)) * 100
            return dict(
                solved=int(values.sum()),
                attempts=values.size,
                pct=round(float(fits.mean()), 6),
                per_fit=values.sum((0, 1)).tolist(),
            )

        peers = {
            "official": stats(ref[..., :1]),
            "direct": stats(ref[..., 1:4]),
            "guarded_a": stats(ref[..., 4:]),
        }
        for label, values in zip(peers, (ref[..., :1], ref[..., 1:4], ref[..., 4:]), strict=True):
            diff = win.mean(-1) - values.mean(-1)
            peers[label]["fiber_minus_reference_pp"] = round(float(diff.mean() * 100), 6)
            peers[label]["pairs_ahead_tied_behind"] = [
                int((diff > 0).sum()),
                int((diff == 0).sum()),
                int((diff < 0).sum()),
            ]
        report.setdefault(task, {})[level] = dict(
            episodes=len(episodes),
            distinct_pairs=len(pairs),
            fiber=stats(win),
            first_plan=int((win & (hit <= 25)).sum()),
            mean_capped_steps=round(float(np.where(win, hit, 50).mean()), 6),
            reference=peers,
        )
    require(next(reader, None) is None, "Extra trials")
    return report


def check(directory=ROOT, root=None, source=None, snapshot=None, export=False):
    if root is not None:
        text, meta = tabulate(root, source, snapshot)
    else:
        require(not export, "Supply the traces")
        text, meta = (directory / "trials.csv").read_text(), read(directory / "provenance.json")
    report = summary(text, meta)
    if root is not None:
        for r in read(source / "results/v1.0.0/summary.json"):
            name = r["model"]
            if name == "official" or name.startswith("SADL+INTACT single_task "):
                stats = report[r["task"]][r["mode"]]["reference"][name.split()[-1]]
                require(
                    abs(stats["pct"] - r["success_mean_percent"]) < 1e-6,
                    "Published summary mismatch",
                )

    def pretty(data):
        return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"

    for name, data in (
        ("trials.csv", text),
        ("summary.json", pretty(report)),
        ("provenance.json", pretty(meta)),
    ):
        if export:
            directory.mkdir(exist_ok=True, parents=True)
            with (directory / name).open("x", newline="") as f:
                f.write(data)
        else:
            require((directory / name).read_text() == data, f"Mismatch in {name}")
    for task, level in itertools.product(TASKS, LEVELS):
        d = report[task][level]
        print(task, level, d["fiber"]["solved"], "of 900,", d["first_plan"], "within 25 commands")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, help="Folder with the extracted clear-runs and clear-models"
    )
    p.add_argument("--source", type=Path, default=Path("research/CLEAR-LeWM"))
    p.add_argument("--snapshot", type=Path, default=Path("reports/clear-source"))
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    check(args.out or ROOT, args.root, args.source, args.snapshot, args.out is not None)
