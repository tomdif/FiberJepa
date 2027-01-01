"""Use the upstream World.evaluate loop with a direct RGB-only policy.

This is a policy adapter, not a submission to a leaderboard. Only the evaluator
sees the manifest, start states, task criterion or success outputs. The policy
starts with zero action history. Canonical manifest runs are restricted to the
locked replication fits. A development smoke test uses the original seed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA
from .omni_v12_cycle import ROOT, read
from .omni_v12_reference import BatchActor, revision
from .omni_v12_replication import SEEDS


def sample_dev(db, parts, manifest, episodes, seed):
    from clear_lewm.tasks import (
        pair_diagnostics,
        tworoom_invalid_transition_prefix,
        tworoom_source_window_clean,
    )

    datasets, manifests, protocols, _ = parts
    spec = protocols.protocol_from_dict(manifest["protocol"], strict=True)
    f = db._f
    starts, goals, e, _ = datasets.valid_pairs(f, spec.goal_offset)
    ok = np.isin(e[starts], episodes)
    starts, goals = starts[ok], goals[ok]
    diag = pair_diagnostics(f, db.task, starts, goals)
    mask = ~manifests._criterion_initial_success(diag, db.task, spec)
    if db.task == "tworoom":
        if spec.tworoom_source_window_clean:
            mask &= tworoom_source_window_clean(tworoom_invalid_transition_prefix(f), starts, goals)
        if spec.tworoom_crossroom_only:
            for field in ["cross_room", "start_clear", "goal_clear"]:
                mask &= diag.extras[field]
    if db.task in spec.min_difficulty:
        mask &= manifests._criterion_difficulty(diag, db.task, spec) >= spec.min_difficulty[db.task]
    eligible = starts[mask]
    n = min(len(np.unique(e[eligible])), 96)
    choices = datasets.sample_rows(eligible, e, num_eval=n, seed=seed, mode=spec.sampling)
    return [dict(start_row=int(i), goal_row=int(i + spec.goal_offset), episode_id=int(e[i])) for i in choices]


def run(a, actor=BatchActor):
    import cv2
    import stable_worldmodel as swm
    from omegaconf import OmegaConf, open_dict

    from fiber.data import FILE_NAMES, Archive

    from .omni_v10_clear_lewm_strict import _import_clear_lewm

    cv2.setNumThreads(1)
    task = a.task
    root = ROOT / task
    official = a.smoke == 0
    if official:
        if a.fit not in SEEDS:
            raise ValueError("Use only the new training runs for the published manifests")
        name = f"{a.trial}_s{a.fit}"
        base = root / ("replication_" + a.trial)
        model_path = base / name / f"model_{a.steps}.pt"
        if file_digest(model_path) != read(base / "weights.json")[name]:
            raise RuntimeError("Unregistered fit")
        out = base / "reference" / name / f"strict_eval{a.seed}"
    else:
        if a.fit != 0 or not 1 <= a.smoke <= 96:
            raise ValueError("Smoke uses seed zero on development episodes only")
        model_path = root / f"{a.trial}_s0" / f"model_{a.steps}.pt"
        out = root / "adapter_dev" / f"{a.trial}_{a.steps}_{a.smoke}_s{a.seed}_{a.tag}"
    out.mkdir(exist_ok=True, parents=True)
    f = (out / ".lock").open("a")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index_path = root / "index.json"
    index = read(index_path)
    src = a.clear / "manifests" / "v0.9" / task / f"strict-seed{a.seed}-n100.json"
    repo = revision(a.clear, "18275b66b26899ea451ecdfacf4710a7c3062e5c")
    lewm = revision(a.upstream, "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac")
    if file_digest(src) != index["manifest_digests"][src.name]:
        raise RuntimeError("Changed manifest")
    parts = _import_clear_lewm(a.clear)
    data, manifests, protocols, runner = parts
    manifest = manifests.load_manifest(src)
    spec = protocols.protocol_from_dict(manifest["protocol"], strict=True)
    if spec.eval_budget != 50 or spec.goal_offset != 25:
        raise ValueError("Unexpected protocol")
    if official:
        pairs = manifest["pairs"]
        if len(pairs) != 100:
            raise RuntimeError("Need exact manifest")
    else:
        db = Archive(task, root=a.data)
        try:
            rows = sample_dev(db, parts, manifest, index["splits"]["dev"], a.seed)
            pairs = rows[: a.smoke]
            column = data.episode_column(db._f)
            for pair in pairs:
                pair["start_step"] = int(pair["start_row"] - db._f["ep_offset"][pair["episode_id"]])
                if int(db._f[column][pair["start_row"]]) != pair["episode_id"]:
                    raise ValueError("Mismatch")
        finally:
            db.close()
    train = set(index["splits"]["train"])
    exclude = set().union(*(set(values) for values in index["splits"].values())) if official else train
    if any(x["episode_id"] in exclude for x in pairs):
        raise ValueError("Episode overlap")
    ck = torch.load(model_path, map_location="cpu", weights_only=True)
    if (
        ck["meta"]["index_sha256"] != file_digest(index_path)
        or ck["meta"]["seed"] != a.fit
        or ck["cfg"]["axes"] != 2
        or ck["step"] != a.steps
    ):
        raise ValueError("Training provenance mismatch")
    policy_model = DirectJEPA(**ck["cfg"])
    policy_model.load_state_dict(ck["state"])
    policy = actor(policy_model.to(memory_format=torch.channels_last))
    runner._seed_everything(a.seed, cpu_threads=2)
    cfg = runner._compose_config(task, a.upstream.resolve())
    with open_dict(cfg):
        cfg.eval.num_eval = len(pairs)
        cfg.eval.goal_offset_steps = int(spec.goal_offset)
        cfg.eval.eval_budget = int(spec.eval_budget)
        cfg.world.num_envs = len(pairs)
        cfg.world.max_episode_steps = 2 * int(spec.eval_budget)
        cfg.seed = a.seed
    path = a.data / FILE_NAMES[task]
    fp = manifest["dataset"]["fingerprint"]
    check = data.file_sha256 if fp["kind"] == "file-sha256" else data.metadata_fingerprint
    if check(path) != fp["value"]:
        raise ValueError("Dataset changed")
    dataset = swm.data.HDF5Dataset(path=path, keys_to_cache=cfg.dataset.keys_to_cache, cache_dir=a.data)
    packages = {
        k: importlib.metadata.version(k)
        for k in [
            "stable-worldmodel",
            "mujoco",
            "ogbench",
            "pymunk",
            "torch",
            "numpy",
            "gymnasium",
            "hydra-core",
            "omegaconf",
            "shapely",
        ]
    }
    meta = dict(
        task=task,
        split="official" if official else "dev",
        fit=a.fit,
        seed=a.seed,
        model=file_digest(model_path),
        source=file_digest(Path(__file__)),
        model_code=file_digest(Path(__file__).with_name("omni_v12_control.py")),
        actor_code=file_digest(Path(__file__).with_name("omni_v12_reference.py")),
        index=file_digest(index_path),
        manifest=file_digest(src),
        dataset=fp,
        clear=repo,
        upstream=lewm,
        packages=packages,
        policy=f"{a.trial}, {actor.__name__}, no prehistory",
        commit=3,
        budget=spec.eval_budget,
        device="cpu",
        count=len(pairs),
        normalization="fixed RGB/127.5 - 1",
    )
    lock = out / "protocol.json"
    if lock.exists() and read(lock) != meta:
        raise RuntimeError("Do not change a registered evaluation")
    if not lock.exists():
        save_json(lock, meta)
    if (out / "score.json").exists():
        print("Previously completed", out, flush=True)
        return
    print("Creating world", meta, flush=True)
    before = time.monotonic()
    world = swm.World(**cfg.world, image_shape=(224, 224))
    try:
        if spec.success_mode != "task-sustained":
            raise RuntimeError("Expected strict success criteria")
        runner._install_task_success(world, task, spec)
        world.set_policy(policy)
        results = world.evaluate(
            dataset=dataset,
            start_steps=[x["start_step"] for x in pairs],
            goal_offset=spec.goal_offset,
            eval_budget=spec.eval_budget,
            episodes_idx=[x["episode_id"] for x in pairs],
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        )
    finally:
        # OGBench does not release all EGL contexts through World.close.
        # Close them while the EGL display still exists, after evaluation.
        try:
            if task == "cube":
                for wrapped in world.envs.envs:
                    base_env = wrapped.unwrapped
                    renderer = getattr(base_env, "_renderer", None)
                    if renderer is not None:
                        renderer.close()
                        base_env._renderer = None
        finally:
            world.close()
    # Check the actual RGB data presented to the actor against each manifest.
    with_archive = Archive(task, root=a.data)
    try:
        for field, expected in [("start_row", policy.initial_hash), ("goal_row", policy.goal_hash)]:
            h = hashlib.sha256()
            for row in pairs:
                h.update(np.ascontiguousarray(with_archive._f["pixels"][row[field]]).tobytes())
            if h.hexdigest() != expected:
                raise RuntimeError("Input images do not match manifest " + field)
    finally:
        with_archive.close()
    wins = np.asarray(results["episode_successes"], dtype=bool)
    if wins.shape != (len(pairs),) or not np.isclose(wins.mean() * 100, results["success_rate"]):
        raise RuntimeError("Invalid results")
    with (out / "actions.npy").open("wb") as g:
        np.save(g, np.stack(policy.outputs), allow_pickle=False)
    receipt = dict(
        protocol=file_digest(lock),
        wins=int(wins.sum()),
        n=len(wins),
        sr=100 * wins.mean(),
        steps=policy.steps,
        wall_s=time.monotonic() - before,
        batch_query_ms=policy.timings,
        initial_hash=policy.initial_hash,
        goal_hash=policy.goal_hash,
        action_sha=file_digest(out / "actions.npy"),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scores=[
            dict(episode=x["episode_id"], start=x["start_row"], goal=x["goal_row"], success=bool(win))
            for x, win in zip(pairs, wins, strict=True)
        ],
    )
    save_json(out / "score.json", receipt)
    print(out, {k: v for k, v in receipt.items() if not isinstance(v, list)}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["tworoom", "reacher"], required=True)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--trial", default="baseline")
    p.add_argument("--fit", type=int, required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 42], required=True)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--tag", default="first")
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--upstream", type=Path, default=Path("scratch/v12_official/le-wm"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    run(p.parse_args())
