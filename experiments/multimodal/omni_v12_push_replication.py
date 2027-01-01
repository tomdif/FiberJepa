"""Lock the signed-effect arm against zero auxiliary weight with identical RNG and optimizer."""

from __future__ import annotations

import fcntl
import shutil
from pathlib import Path

import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read, stamp
from .omni_v12_replication import COUNT, SEEDS, cluster_stats, invoke, verify_rows

WEIGHTS = {"off": 0.0, "signed": 0.07}
BASE = ROOT / "pusht"
DEST = BASE / "replication_effect_v1"


def plan():
    modules = [
        "push_replication",
        "replication",
        "cache",
        "control",
        "cycle",
        "path",
        "action_effect",
        "evaluate",
    ]
    scripts = [Path(__file__).with_name("omni_v12_" + n + ".py") for n in modules]
    scores = {
        k: read(BASE / "metrics" / f"{k}_s0_5000_c3" / "summary.json")["summary"]["wins"]
        for k in ("baseline", "effect_swap", "effect_signed")
    }
    return dict(
        task="pusht",
        seeds=list(SEEDS),
        arms=WEIGHTS,
        steps=5000,
        batch=128,
        training="cuda",
        split="confirm",
        n=COUNT,
        mode="strict",
        criterion="50-step paired signed minus off. Secondary by 25 and latency",
        eval_seed=0,
        eval_device="cpu",
        commit=3,
        sources={p.name: file_digest(p) for p in scripts},
        index=file_digest(BASE / "index.json"),
        development_wins=scores,
        note="Exploratory 3/96 improvement over the original model. Replicate against a new same-sampler zero-weight control.",
    )


def run():
    DEST.mkdir(exist_ok=True)
    lock = (DEST / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = plan()
    p = DEST / "plan.json"
    if p.exists():
        if read(p)["protocol"] != spec:
            raise ValueError("changed plan")
    else:
        if any((BASE / "metrics").glob("*confirm*")) or any(DEST.glob("*/model_*.pt")):
            raise ValueError("dirty panel")
        save_json(p, dict(at=stamp(), protocol=spec))
    print("Registered", p, file_digest(p), flush=True)
    models = {}
    for j, seed in enumerate(SEEDS):
        for kind in ("signed", "off") if j % 2 == 0 else ("off", "signed"):
            name = f"{kind}_s{seed}"
            target = DEST / name
            if plan() != spec or shutil.disk_usage(DEST).free < 8 * (1 << 30):
                raise RuntimeError("Changed source or low disk")
            if not (target / "done.json").is_file():
                invoke(
                    "action_effect",
                    "--seed",
                    seed,
                    "--kind",
                    "signed",
                    "--weight",
                    WEIGHTS[kind],
                    "--out",
                    target,
                )
            meta = read(target / "run.json")
            sha = file_digest(target / "model_5000.pt")
            if (
                meta["aux_weight"] != WEIGHTS[kind]
                or meta["seed"] != seed
                or meta["kind"] != "signed"
                or meta["index_sha256"] != spec["index"]
                or meta["steps"] != 5000
                or meta["batch"] != 128
                or sha != read(target / "done.json")["sha256"]
            ):
                raise RuntimeError("wrong fit")
            models[name] = sha
    reg = DEST / "weights.json"
    if reg.exists() and read(reg) != models:
        raise ValueError("changed weights")
    if not reg.exists():
        save_json(reg, models)
    anchor = None
    table = {k: [] for k in WEIGHTS}
    for seed in SEEDS:
        for kind in WEIGHTS:
            name = f"{kind}_s{seed}"
            m = DEST / name / "model_5000.pt"
            out = DEST / "confirm" / name
            if plan() != spec or file_digest(m) != models[name]:
                raise ValueError("changed protocol")
            invoke(
                "evaluate",
                "--index",
                BASE / "index.json",
                "--model",
                m,
                "--out",
                out,
                "--split",
                "confirm",
                "--count",
                COUNT,
                "--budget",
                50,
                "--commit",
                3,
            )
            rows = verify_rows(out, m, "pusht")
            ids = [(x["pair"], x["reset_hash"]) for x in rows]
            if anchor is not None and ids != anchor:
                raise ValueError("Unpaired")
            anchor = ids
            table[kind].append([x["hit"] for x in rows])
    outcomes = {}
    for budget in (50, 25):
        success = {k: ((np.array(v) > 0) & (np.array(v) <= budget)).astype(int) for k, v in table.items()}
        outcomes[str(budget)] = dict(
            totals_by_seed={k: v.sum(1).tolist() for k, v in success.items()},
            **cluster_stats(success["signed"] - success["off"]),
        )
    save_json(
        DEST / "comparison.json",
        dict(time=stamp(), lock_sha=file_digest(p), models=models, outcomes=outcomes),
    )
    print(stamp(), outcomes, flush=True)


if __name__ == "__main__":
    run()
