"""A disjoint PushT long-horizon development ladder and a fresh confirmation split.

A cross-trajectory target only uses the image from an unrelated episode. The
simulator assigns goals independently of the policy and enforces the upstream
Moderate object criterion. This is an internal stress test, not a CLEAR score.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA
from .omni_v12_cycle import ROOT, read
from .omni_v12_evaluate import VisualAgent, restore_start, run_episode, summarize


def sample(index, db, split, parts, protocol, n):
    from clear_lewm.tasks import pair_diagnostics

    rng = np.random.default_rng(602225 if split == "dev" else 805230)
    pool = index["splits"]["dev" if split == "dev" else "reserve"]
    if split != "dev":
        pool = pool[:1400]
    lengths = db._f["ep_len"][:]
    offsets = db._f["ep_offset"][:]
    pool = np.array([e for e in pool if lengths[e] >= 80])
    if len(pool) < 2 * n:
        raise ValueError("too few independent episodes")
    pools = {}
    for gap in (75, 0):
        ids = rng.permutation(pool)
        pairs = []
        for j in range(n):
            e = int(ids[j])
            f = int(ids[j + n]) if gap == 0 else e
            carried = False
            for trial in range(80):
                if gap:
                    s = offsets[e] + rng.integers(0, lengths[e] - gap)
                    g = s + gap
                else:
                    s = offsets[e] + rng.integers(0, lengths[e] // 2)
                    g = offsets[f] + rng.integers(lengths[f] // 2, lengths[f])
                d = pair_diagnostics(db._f, "pusht", np.array([s]), np.array([g]))
                if not parts[1]._criterion_initial_success(d, "pusht", protocol)[0]:
                    carried = True
                    break
            if not carried:
                raise RuntimeError("pre-solved episode")
            pairs.append(
                dict(start_row=int(s), goal_row=int(g), episode_id=e, target_episode_id=f, redraws=trial)
            )
        pools["cross" if not gap else "h75"] = pairs
    return pools


def run(a):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = ROOT / "pusht"
    idx = read(p / "index.json")
    parts = _import_clear_lewm(Path("scratch/CLEAR-LeWM"))
    protocol = parts[2].PROTOCOLS["moderate"]
    db = Archive("pusht", root=Path("/root/jepa-lab/data"))
    env = make_env("pusht")
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    assert ck["meta"]["index_sha256"] == file_digest(p / "index.json")
    m = DirectJEPA(**ck["cfg"])
    m.load_state_dict(ck["state"])
    event = None
    if a.mask:
        from .omni_v12_invariant import WorldOnly

        event = file_digest(a.mask)
        actor = WorldOnly(m, "cpu", 3, 1.0, 0.0, spec=read(a.mask))
    else:
        actor = VisualAgent(m.to(memory_format=torch.channels_last).eval(), "cpu")
    try:
        n = 64 if a.split == "dev" else 160
        plan = sample(idx, db, a.split, parts, protocol, n)
        shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
        parts[3]._install_task_success(shim, "pusht", protocol)
        dest = ROOT / "long_push" / a.split / a.name
        dest.mkdir(parents=True, exist_ok=True)
        receipt = dict(
            source=file_digest(Path(__file__)),
            model=file_digest(a.model),
            mask=event,
            split=a.split,
            n=n,
            index=file_digest(p / "index.json"),
            pairs=plan,
            budget={"cross": 100, "h75": 110},
            criterion="moderate",
        )
        cfg = dest / "plan.json"
        if cfg.exists() and read(cfg) != receipt:
            raise ValueError("changed protocol")
        save_json(cfg, receipt)
        totals = {}
        for group, rows in plan.items():
            scores = []
            for j, row in enumerate(rows):
                f = dest / f"{group}_{j:03}.json"
                if f.exists():
                    r = read(f)
                else:
                    seed = 550000 + j + (0 if group == "cross" else 1000)
                    view, goal, key = restore_start(db, env, row, seed, dest, _configure_pair)
                    r = run_episode(view, env, goal, actor, receipt["budget"][group], "pusht")
                    r.update(pair=row, identity=key, seed=seed)
                    save_json(f, r)
                assert r["pair"] == row
                scores.append(r)
            totals[group] = summarize(scores)
            print(a.name, a.split, group, totals[group], flush=True)
        save_json(dest / "results.json", totals)
    finally:
        db.close()
        close_env(env)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=ROOT / "pusht/baseline_s0/model_5000.pt")
    p.add_argument("--mask", type=Path)
    p.add_argument("--split", choices=["dev", "confirm"], default="dev")
    p.add_argument("--name", default="baseline_s0")
    run(p.parse_args())
