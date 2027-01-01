"""Freeze a matched two-arm comparison before training and opening confirmation tasks.

A single development run can nominate a change. The primary metric here is the
paired difference in 50-step successes averaged over tasks and training seeds.
Report the 25-step prefixes, per-model results, losses as well as gains,
and uncertainty across unique tasks. No hyperparameter search on this split.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import BASE, ROOT, checked_rows, compare, read, stamp

SEEDS = (3072, 3073, 3074)
KINDS = ("spatial", "coherence")
COUNT = 200


def cluster_stats(delta):
    a = np.asarray(delta, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) < 2:
        raise ValueError("Need training seeds crossed with tasks")
    rng = np.random.default_rng(3276)
    seed = rng.integers(len(a), size=(10000, len(a)))
    task = rng.integers(a.shape[1], size=(10000, a.shape[1]))
    dist = a[seed[:, :, None], task[:, None, :]].mean((1, 2))
    means = a.mean(1)
    pct = lambda x: np.round(100 * np.percentile(x, [2.5, 97.5]), 3).tolist()
    return dict(
        delta_pp=100 * a.mean(),
        seed_delta_pp=(100 * means).tolist(),
        gains_by_fit=(a > 0).sum(1).tolist(),
        losses_by_fit=(a < 0).sum(1).tolist(),
        seed_sd_pp=100 * means.std(ddof=1),
        ci_crossed_pp=pct(dist),
        ci_task_pp=pct(a.mean(0)[task].mean(1)),
    )


def plan(task):
    code = Path(__file__).parent
    srcs = [
        code / f"omni_v12_{k}.py"
        for k in ["control", "coherence", "evaluate", "replication", "cache", "cycle"]
    ]
    srcs.extend(code / f for f in ["omni_v11_clear_paired25.py", "omni_v10_clear_lewm_strict.py"])
    return dict(
        task=task,
        train_seeds=list(SEEDS),
        arms=list(KINDS),
        config=BASE,
        train_device="cuda",
        batch=128,
        commit=3,
        eval_device="cpu",
        split="confirm",
        mode="strict",
        evaluation_seed=0,
        n=COUNT,
        budget=50,
        primary="coherence minus spatial, 50-step successes",
        secondary="success by step 25, latency, seed means",
        index_sha=file_digest(ROOT / task / "index.json"),
        sources={f.name: file_digest(f) for f in srcs},
    )


def verify_rows(folder, weights, task):
    info = read(folder / "summary.json")
    meta = info["meta"]
    require = dict(
        task=task,
        mode="strict",
        seed=0,
        budget=50,
        split="confirm",
        device="cpu",
        commit=3,
        gain=1.0,
        blend=0.0,
        controller="VisualAgent",
        model_sha=file_digest(weights),
        index_sha=file_digest(ROOT / task / "index.json"),
    )
    if not info["complete"] or info["requested"] != COUNT or any(meta[k] != v for k, v in require.items()):
        raise ValueError("Configuration changed")
    rows = [read(folder / f"task_{i:03}.json") for i in range(COUNT)]
    ids = {x["pair"]["episode_id"] for x in rows}
    splits = read(ROOT / task / "index.json")["splits"]
    if (
        len(ids) != COUNT
        or ids - set(splits["confirm"])
        or any(ids & set(splits[k]) for k in ("train", "dev", "reserve"))
    ):
        raise RuntimeError("Episode contamination")
    for i, x in enumerate(rows):
        if (
            x["key"] != info["key"]
            or x["seed"] != i
            or x["solved"] != (0 < x["hit"] <= 50)
            or len(x["actions"]) != (x["hit"] or 50)
        ):
            raise RuntimeError("Invalid episode")
    if sum(x["solved"] for x in rows) != info["summary"]["wins"]:
        raise ValueError("Wrong score")
    return rows


def invoke(module, *args):
    subprocess.run(
        [sys.executable, "-u", "-m", "experiments.multimodal.omni_v12_" + module, *map(str, args)], check=True
    )


def run(task):
    root = ROOT / task
    dest = root / "replication_v1"
    dest.mkdir(exist_ok=True)
    lock = (dest / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # This condition only examines the original development trial. The 200
    # confirmation tasks and all six new models remain untouched at selection.
    paired = compare(*[checked_rows(root / "metrics" / f"{k}_s0_5000_c3") for k in ("baseline", "coherence")])
    if not paired["selected"]:
        raise ValueError(f"Development change did not qualify: {paired}")
    protocol = plan(task)
    fp = dest / "plan.json"
    if fp.exists():
        if read(fp)["protocol"] != protocol:
            raise ValueError("Changed a frozen comparison")
    else:
        if any((root / "resets/confirm_strict_0").glob("*.npz")):
            raise ValueError("This confirmation panel has already been used")
        save_json(fp, dict(protocol=protocol, at=stamp(), development=paired))
    print(stamp(), "Locked", fp, file_digest(fp), flush=True)
    train_args = [item for k, v in BASE.items() for item in ("--" + k, v)]
    models = {}
    for j, seed in enumerate(SEEDS):
        for kind in KINDS[::-1] if j % 2 == 0 else KINDS:
            out = dest / f"{kind}_s{seed}"
            model = out / "model_5000.pt"
            if plan(task) != protocol:
                raise ValueError("Source changed")
            if not (out / "done.json").exists():
                if shutil.disk_usage(root).free < 10 * (1 << 30):
                    raise RuntimeError("Low disk")
                print(stamp(), "Train", out, flush=True)
                invoke(
                    "control",
                    "--out",
                    out,
                    "--visual",
                    kind,
                    "--seed",
                    seed,
                    "--index",
                    root / "index.json",
                    "--cache",
                    f"/dev/shm/omni_v12_{task}",
                    *train_args,
                )
            cfg = read(out / "run.json")
            if (
                cfg["visual"] != kind
                or cfg["seed"] != seed
                or cfg["batch"] != 128
                or any(cfg[k] != v for k, v in BASE.items())
                or file_digest(model) != read(out / "done.json")["sha256"]
            ):
                raise ValueError("Wrong model")
            models[out.name] = file_digest(model)
    # Finish and freeze all fits before requesting any evaluation scores.
    register = dest / "weights.json"
    if register.exists() and models != read(register):
        raise ValueError("Weights changed")
    if not register.exists():
        save_json(register, models)
    table = {k: [] for k in KINDS}
    anchor = None
    for j, seed in enumerate(SEEDS):
        for kind in KINDS[::-1] if j % 2 else KINDS:
            name = f"{kind}_s{seed}"
            model = dest / name / "model_5000.pt"
            report = dest / "confirm" / name
            if plan(task) != protocol or file_digest(model) != models[name]:
                raise ValueError("Configuration changed")
            invoke(
                "evaluate",
                "--index",
                root / "index.json",
                "--model",
                model,
                "--out",
                report,
                "--split",
                "confirm",
                "--mode",
                "strict",
                "--seed",
                0,
                "--budget",
                50,
                "--commit",
                3,
                "--count",
                COUNT,
            )
            rows = verify_rows(report, model, task)
            identity = [(r["pair"], r["reset_hash"]) for r in rows]
            if anchor is not None and anchor != identity:
                raise ValueError("Reset mismatch across arms")
            anchor = identity
            table[kind].append([r["hit"] for r in rows])
    outcomes = {}
    for budget in (50, 25):
        panels = {k: ((np.array(v) > 0) & (np.array(v) <= budget)).astype(int) for k, v in table.items()}
        outcomes[str(budget)] = dict(
            totals_by_seed={k: x.sum(1).tolist() for k, x in panels.items()},
            **cluster_stats(panels["coherence"] - panels["spatial"]),
        )
    receipt = dict(
        time=stamp(), models=models, lock_sha=file_digest(fp), n=COUNT, seeds=list(SEEDS), outcomes=outcomes
    )
    save_json(dest / "comparison.json", receipt)
    print(stamp(), "Complete", json.dumps(outcomes), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["cube", "pusht"], default="cube")
    run(p.parse_args().task)
