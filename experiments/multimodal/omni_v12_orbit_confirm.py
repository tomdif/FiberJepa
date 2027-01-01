"""Frozen model comparison on three predeclared held-out panels."""

import argparse
import fcntl
from pathlib import Path
from types import SimpleNamespace

import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA
from .omni_v12_cross import sample
from .omni_v12_cycle import read, stamp
from .omni_v12_evaluate import VisualAgent, panel, restore_start, run_episode, summarize
from .omni_v12_orbit import Body
from .omni_v12_orbit_eval import Agent
from .omni_v12_orbit_fits import DATA, OUT, POLAR, SEEDS, check, name


def load_policy(kind, seed):
    if kind == "signed":
        base = DATA / "replication_effect_v1"
        k = f"signed_s{seed}"
        path = base / k / "model_5000.pt"
        assert file_digest(path) == read(base / "weights.json")[k]
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m = DirectJEPA(**ck["cfg"])
        m.load_state_dict(ck["state"])
        actor = VisualAgent(m.to(memory_format=torch.channels_last), "cpu")
    else:
        k = name(kind, seed)
        path = POLAR / k / "weights.pt"
        assert file_digest(path) == read(OUT / "weights.json")["fits"][k]
        ck = torch.load(path, map_location="cpu", weights_only=True)
        m = Body()
        m.load_state_dict(ck["state"])
        actor = Agent(m, "self", 3)
    return actor, file_digest(path)


def compare(a):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm

    check()
    lock = read(OUT / "weights.json")
    assert lock["protocol"] == file_digest(OUT / "plan.json") and len(lock["fits"]) == 6
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    idx = read(DATA / "index.json")
    parts = _import_clear_lewm(Path("scratch/CLEAR-LeWM"))
    src = Path("scratch/CLEAR-LeWM/manifests/v0.9/pusht/strict-seed0-n100.json")
    assert file_digest(src) == idx["manifest_digests"][src.name]
    ref = parts[1].load_manifest(src)
    db = Archive("pusht", root=Path("/root/jepa-lab/data"))
    mode = parts[2].PROTOCOLS["moderate"]
    folder = OUT / "fresh"
    folder.mkdir(exist_ok=True, parents=True)
    guard = (folder / f".{a.kind}").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        fp = ref["dataset"]["fingerprint"]
        inspect = parts[0].file_sha256 if fp["kind"] == "file-sha256" else parts[0].metadata_fingerprint
        assert inspect(db.path) == fp["value"]
        short = idx["splits"]["reserve"][1400:2200]
        strict, pairs = panel(db, parts, ref, "reserve", short, 0)
        assert len(pairs) >= 200
        groups = {"short": pairs[:200], **sample(idx, db, "confirm", parts, mode, 160)}
        budget = {"short": 50, "h75": 110, "cross": 100}
        invalid = set().union(*(set(idx["splits"][k]) for k in ["train", "dev", "confirm"]))
        assert all(
            q["episode_id"] not in invalid and q.get("target_episode_id", -1) not in invalid
            for rows in groups.values()
            for q in rows
        )
        spec = dict(
            pairs=groups,
            protocol=file_digest(OUT / "plan.json"),
            weights=file_digest(OUT / "weights.json"),
            source=file_digest(Path(__file__)),
            criteria=["strict", "moderate", "moderate"],
            budget=budget,
        )
        path = folder / f"plan_{a.kind}.json"
        if path.exists():
            assert read(path) == spec
        else:
            save_json(path, spec)
        for seed in SEEDS:
            actor, sha = load_policy(a.kind, seed)
            dest = folder / f"{a.kind}_s{seed}"
            dest.mkdir(exist_ok=True, parents=True)
            totals = {}
            for group, rows in groups.items():
                env = make_env("pusht")
                try:
                    shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
                    parts[3]._install_task_success(shim, "pusht", strict if group == "short" else mode)
                    scores = []
                    for j, row in enumerate(rows):
                        f = dest / f"{group}_{j:03}.json"
                        key = j + dict(short=0, cross=550000, h75=551000)[group]
                        if f.exists():
                            r = read(f)
                        else:
                            view, goal, identity = restore_start(db, env, row, key, dest, _configure_pair)
                            r = run_episode(view, env, goal, actor, budget[group], "pusht")
                            r.update(pair=row, identity=identity, seed=key, sha=sha)
                            save_json(f, r)
                        assert r["pair"] == row and r["sha"] == sha and r["seed"] == key
                        scores.append(r)
                    totals[group] = summarize(scores)
                    print(stamp(), a.kind, seed, group, totals[group], flush=True)
                finally:
                    close_env(env)
            save_json(dest / "results.json", totals)
    finally:
        db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["signed", "no_pred", "full"], required=True)
    compare(p.parse_args())
