"""Run paired development experiments with a persistent, failure-driven queue.

Do not select experiments on confirmation or official results. Contact,
distance, and outcome summaries are for evaluation only. Every learner has
one source of data: cached pixels and executed actions from training episodes.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json

ROOT = Path("results/multimodal/omni_v12")
BASE = dict(
    chunk=6,
    arrival=0.0,
    cumulative=0.0,
    drop=0.5,
    local=0.35,
    forward=0.25,
    gap=30,
    noise=0.03,
    lr=0.0007,
    steps=5000,
)
N = 96


def read(path):
    return json.loads(path.read_text())


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def checked_rows(path):
    report = read(path / "summary.json")
    meta = report["meta"]
    if (meta["split"], meta["seed"], meta["mode"], meta["budget"]) != ("dev", 0, "strict", 50):
        raise ValueError("Selection is restricted to the strict development panel")
    if (
        not report["complete"]
        or report["summary"]["n"] != N
        or file_digest(Path(meta["weights"])) != meta["model_sha"]
    ):
        raise ValueError("Incomplete run or wrong checkpoint")
    rows = [read(path / f"task_{i:03}.json") for i in range(N)]
    if len({r["pair"]["episode_id"] for r in rows}) != N:
        raise ValueError("Repeated development episode")
    if any(
        r["key"] != report["key"] or r["solved"] != (r["hit"] > 0) or len(r["actions"]) != (r["hit"] or 50)
        for r in rows
    ):
        raise ValueError("Corrupt or mixed development rows")
    if sum(int(r["solved"]) for r in rows) != report["summary"]["wins"]:
        raise ValueError("Bad summary")
    return rows


def compare(old, new):
    if (
        len(old) != len(new)
        or not old
        or any((a["pair"], a["reset_hash"]) != (b["pair"], b["reset_hash"]) for a, b in zip(old, new))
    ):
        raise ValueError("Incompatible initial conditions")
    at50 = np.array([int(r["solved"]) for r in new]) - np.array([int(r["solved"]) for r in old])
    at25 = np.array([int(0 < r["hit"] <= 25) for r in new]) - np.array([int(0 < r["hit"] <= 25) for r in old])
    draws = np.random.default_rng(1685).integers(len(old), size=(5000, len(old)))
    ci = np.round(100 * np.percentile(at50[draws].mean(1), [2.5, 97.5]), 2).tolist()
    # A development incumbent is a training lead, never a claimed benchmark win.
    chosen = (at50.sum() >= 2 and at25.sum() >= -2) or (at50.sum() >= 0 and at25.sum() >= 4)
    return dict(
        wins_added=int((at50 > 0).sum()),
        wins_lost=int((at50 < 0).sum()),
        delta_50=int(at50.sum()),
        delta_25=int(at25.sum()),
        ci_dev_pp=ci,
        selected=bool(chosen),
    )


def propose(rows, cfg, seen):
    """Change one factor. Choose the order from the current incumbent's failures."""
    misses = [r for r in rows if not r["solved"]]
    near = sum(r.get("best_m", float("inf")) < 0.03 for r in misses)
    late = sum(r["hit"] > 25 for r in rows)
    precision = bool(misses and near >= len(misses) / 2)
    precision_changes = [
        ("cumulative", 0.24, "Penalize drift in integrated controls within a chunk"),
        ("arrival", 0.25, "Train zero increments after nearby goals"),
        ("chunk", 4, "Shorten the predicted sequence for contact precision"),
        ("drop", 0.85, "Rely less on action autocorrelation"),
    ]
    approach_changes = [
        ("local", 0.10, "Put more weight on goals beyond the immediate motion"),
        ("chunk", 9, "Learn longer coordinated approaches"),
        ("gap", 40, "Include larger goal separations"),
        ("drop", 0.25, "Use longer stretches of observed command history"),
    ]
    schedule = precision_changes + approach_changes if precision else approach_changes + precision_changes
    if late > len(rows) / 4:
        schedule.insert(1, ("local", 0.15, "Trade some short-step imitation for earlier arrival"))
    schedule.extend(
        [
            ("noise", 0.10, "Reduce appearance sensitivity"),
            ("forward", 0.5, "Strengthen latent prediction"),
            ("steps", 10000, "Test whether further optimization transfers to rollouts"),
        ]
    )
    for key, value, reason in schedule:
        candidate = cfg | {key: value}
        if candidate != cfg and candidate not in seen:
            return dict(
                config=candidate,
                change=key,
                reason=reason,
                failures=len(misses),
                close_misses=near,
                late=late,
            )
    return None


def make_entry(task, name, cfg):
    return dict(name=name, config=cfg, metrics=str(ROOT / task / "metrics" / f"{name}_{cfg['steps']}_c3"))


def ensure_score(task, entry):
    run = ROOT / task / entry["name"]
    index = ROOT / task / "index.json"
    cfg = entry["config"]
    envroot = Path("/dev/shm") / f"omni_v12_{task}"
    dest = Path(entry["metrics"])
    model = run / f"model_{cfg['steps']}.pt"
    if not (run / "done.json").exists():
        if shutil.disk_usage(ROOT).free < 10 * (1 << 30):
            raise RuntimeError("Low disk space, retain existing checkpoints")
        if read(envroot / "progress.json") != {"split": file_digest(index), "processed": 4400}:
            raise ValueError("Restore training cache before resuming this run")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "experiments.multimodal.omni_v12_control",
            "--out",
            str(run),
            "--cache",
            str(envroot),
            "--index",
            str(index),
            "--seed",
            "0",
        ]
        for key, v in cfg.items():
            cmd += ["--" + key, str(v)]
        print(stamp(), "TRAIN", entry["name"], flush=True)
        subprocess.run(cmd, check=True)
    if file_digest(model) != read(run / "done.json")["sha256"]:
        raise ValueError("Training checkpoint mismatch")
    run_cfg = read(run / "run.json")
    if run_cfg["seed"] != 0 or any(run_cfg.get(k, BASE[k]) != v for k, v in cfg.items()):
        raise ValueError("Unexpected training configuration")
    if not (dest / "summary.json").exists() or not read(dest / "summary.json")["complete"]:
        print(stamp(), "EVAL", entry["name"], flush=True)
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "experiments.multimodal.omni_v12_evaluate",
                "--model",
                str(model),
                "--out",
                str(dest),
                "--index",
                str(index),
                "--count",
                str(N),
            ],
            check=True,
        )
    return checked_rows(dest)


def enroll(task, db, entry):
    rows = ensure_score(task, entry)
    if db.get("incumbent"):
        previous = db["incumbent"]
        paired = compare(checked_rows(Path(previous["metrics"])), rows)
        entry.update(versus=previous["name"], comparison=paired)
        if paired["selected"]:
            db["incumbent"] = entry.copy()
    else:
        db["incumbent"] = entry.copy()
    entry.update(completed=stamp(), summary=read(Path(entry["metrics"]) / "summary.json")["summary"])
    db["trials"].append(entry)
    print(stamp(), "RESULT", task, entry, "incumbent", db["incumbent"]["name"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", default=["cube", "pusht"], choices=["cube", "pusht"])
    p.add_argument("--rounds", type=int, default=3, help="New trials per task in this research batch")
    a = p.parse_args()
    cycle_guard = (ROOT / ".cycle.lock").open("a")
    fcntl.flock(cycle_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    trainer = (ROOT / ".trainer.lock").open("a")
    print(stamp(), "Waiting for the active worker to hand off the trainer", flush=True)
    fcntl.flock(trainer, fcntl.LOCK_EX)
    path = ROOT / "cycle.json"
    state = read(path) if path.exists() else {"created": stamp(), "experiments": {}}

    def save():
        state["updated"] = stamp()
        save_json(path, state)

    for t in a.tasks:
        db = state["experiments"].setdefault(t, dict(trials=[]))
        for name, cfg in [("baseline_s0", BASE), ("arrive_s0", BASE | dict(arrival=0.25))]:
            if name == "arrive_s0" and t != "cube":
                continue
            if not any(e["name"] == name for e in db["trials"]):
                enroll(t, db, make_entry(t, name, cfg))
                save()
    for _ in range(a.rounds):
        for t in a.tasks:
            db = state["experiments"][t]
            inc = db["incumbent"]
            if not db.get("pending"):
                perf = checked_rows(Path(inc["metrics"]))
                plan = propose(perf, inc["config"], [r["config"] for r in db["trials"]])
                if plan is None:
                    db["next"] = "Review model and sampling changes"
                    save()
                    continue
                name = f"cycle_{len(db['trials']):03}_{plan['change']}_s0"
                entry = make_entry(t, name, plan.pop("config"))
                entry["rationale"] = plan
                db["pending"] = entry
                save()
            print(stamp(), "NEXT", t, db["pending"], flush=True)
            enroll(t, db, db["pending"])
            db.pop("pending")
            save()
    print(stamp(), "Development batch finished. Next research review required.", flush=True)


if __name__ == "__main__":
    main()
