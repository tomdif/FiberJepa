"""Reused development panel for contact search."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from . import omni_v12_egress as egress
from . import omni_v12_shoot as shoot
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cross import sample
from .omni_v12_cycle import read
from .omni_v12_egress import ExitPolicy
from .omni_v12_evaluate import panel, restore_start, run_episode, summarize
from .omni_v12_impulse import ROOT
from .omni_v12_orbit_fits import DATA, check


def evaluate(a):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    idx = read(DATA / "index.json")
    parts = _import_clear_lewm(Path("scratch/CLEAR-LeWM"))
    src = Path("scratch/CLEAR-LeWM/manifests/v0.9/pusht/strict-seed0-n100.json")
    assert file_digest(src) == idx["manifest_digests"][src.name]
    check()
    db = Archive("pusht", root=Path("/root/jepa-lab/data"))
    mod = parts[2].PROTOCOLS["moderate"]
    try:
        strict, pairs = panel(db, parts, parts[1].load_manifest(src), "dev", idx["splits"]["dev"], 0)
        groups = sample(idx, db, "dev", parts, mod, 64)
        groups["short"] = pairs[:96]
        for kind in a.kinds:
            env = make_env("pusht")
            actor = ExitPolicy(3072, kind, a.horizon, a.width, a.rounds)
            dest = ROOT / "exit_dev" / f"{kind}_{a.horizon}_{a.width}_{a.rounds}"
            dest.mkdir(parents=True, exist_ok=True)
            receipt = dict(
                source=file_digest(Path(__file__)),
                egress=file_digest(Path(egress.__file__)),
                model=actor.proof,
                planner=file_digest(Path(shoot.__file__)),
                k=kind,
                dims=[a.horizon, a.width, a.rounds],
                pairs=groups,
            )
            cfg = dest / "plan.json"
            if cfg.exists() and read(cfg) != receipt:
                raise ValueError("changed protocol")
            save_json(cfg, receipt)
            totals = {}
            for group in a.groups:
                rows = groups[group]
                # Recreate the environment to remove any success wrapper before switching criteria.
                close_env(env)
                env = make_env("pusht")
                shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
                parts[3]._install_task_success(shim, "pusht", strict if group == "short" else mod)
                scores = []
                for j, row in enumerate(rows):
                    f = dest / f"{group}_{j:03}.json"
                    if f.exists():
                        r = read(f)
                    else:
                        seed = j + dict(short=0, cross=550000, h75=551000)[group]
                        view, goal, key = restore_start(db, env, row, seed, dest, _configure_pair)
                        r = run_episode(
                            view, env, goal, actor, dict(short=50, cross=100, h75=110)[group], "pusht"
                        )
                        r.update(trace=actor.trace, pair=row, identity=key, seed=seed)
                        save_json(f, r)
                    assert r["pair"] == row
                    scores.append(r)
                totals[group] = summarize(scores)
                print("dev", kind, group, totals[group], flush=True)
            save_json(dest / ("results_" + "_".join(a.groups) + ".json"), totals)
            close_env(env)
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, default=7)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--groups", nargs="+", default=["cross", "h75", "short"])
    p.add_argument("--kinds", nargs="+", default=["arc"])
    evaluate(p.parse_args())
