"""Run released H-JEPA and LeWM solvers on a second set of pickup sources."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import yaml

from .sources import DOC, digest, require, source, write

SOLVERS = ("hjepa_l4", "lewm")
SEEDS = (42, 43, 44)
BASE = Path("results/stride")
WORK = Path("scratch/stride")


def collect(dest, n):
    """Keep the source indices and the original solver traces. Omit machine paths."""
    out = []
    aggregate = yaml.safe_load((dest / "metrics.yaml").read_text())
    chunks = sorted((dest / "chunks").glob("*.json"))
    require(aggregate["chunk_size"] == 1 and len(chunks) == n, "Missing solver task")
    for k, path in enumerate(chunks):
        require(path.name == f"tasks_{k:03d}-{k + 1:03d}.json", "Wrong order")
        item = json.loads(path.read_text())
        require(len(item["episode_successes"]) == 1, "Batch size")
        ok = item["episode_successes"][0]
        first = item["steps_to_success"][0]
        require(ok == aggregate["episode_successes"][k], "Aggregate changes success")
        if ok:
            require(1 <= first <= 30 and int(first) == first, "Invalid hit")
            require(aggregate["steps_to_success"][k] == first, "Different hit")
        else:
            require(
                math.isnan(first) and math.isnan(aggregate["steps_to_success"][k]),
                "Missing failure sentinel",
            )
        require(item["loaded_eval_original_lengths"] == [2], "Expected image endpoints")
        require(item["solve_records"], "No planning calls")
        out.append(
            dict(
                row=k,
                first=int(first) if ok else 0,
                solve=item["solve_records"],
                digest=digest(path),
            )
        )
    return out


def run(family, seed, pilot=False):
    from scripts.reference_h import INFO, OmegaConf, fetch, planning_eval, repo, reviewed

    split = "dev" if pilot else "reserve"
    if not pilot:
        from .lock import verify

        verify()
    raw = source(split)
    n = 2 if pilot else len(raw["data"])
    key = f"cube_{family}"
    prefix = f"cube/{key}/seed{seed}/"
    weight = prefix + key + "_object.ckpt"
    normal = prefix + "normalizer.pt"
    file = fetch(weight)
    fetch(normal)
    require(
        (repo / "stable_worldmodel").resolve() == Path(planning_eval.swm.__file__).resolve().parent,
        "Evaluator",
    )
    # Same upstream normalizers, per-seed solver, world, goal, command budget
    # and optimizer as scripts/reference_h.py. Only task path and count differ.
    kind = "flat" if family == "lewm" else "l4"
    config = repo / f"h_jepa/config/eval/cube_{kind}.yaml"
    cfg = OmegaConf.load(config)
    cfg.seed = seed
    cfg.eval.num_eval = n
    cfg.policy = str(file.resolve())
    dest = WORK / split / f"{family}_{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    cfg.output.dir = str(dest.resolve())
    panel = dest / "endpoints.pt"
    torch.save(raw, panel)
    cfg.load_eval_trajs_path = str(panel.resolve())
    with torch.serialization.safe_globals(reviewed()):
        obj = torch.load(file, map_location="cpu", weights_only=True)
        meta = dict(
            env="cube",
            model=family,
            seed=seed,
            planner_seed=seed,
            parameters=sum(p.numel() for p in obj.parameters()),
            checkpoint=INFO["files"][weight],
            normalizer=INFO["files"][normal],
            revision=INFO["revision"],
            torch=str(torch.__version__),
            limit=n if pilot else None,
        )
        receipt = dict(
            config=digest(config),
            identities=digest(DOC / "panels.json"),
            split=split,
            n=n,
            release=meta,
            generator=digest(__file__),
        )
        write(dest / "check.json", receipt)
        planning_eval.run_planning_eval(cfg, model=obj.cuda(), results_dir=dest)
    record = dict(**receipt, rows=collect(dest, n))
    write(BASE / split / f"{family}_{seed}.json", record)
    print("Verified", split, family, seed, n, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--family", choices=SOLVERS, nargs="+", default=list(SOLVERS))
    cli.add_argument("--seeds", choices=SEEDS, nargs="+", type=int, default=list(SEEDS))
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    for f in args.family:
        for s in args.seeds:
            run(f, s, args.pilot)
