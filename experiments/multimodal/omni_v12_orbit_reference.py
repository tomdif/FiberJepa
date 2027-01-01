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
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_evaluate import panel
from .omni_v12_orbit import Body, basis, current, local, rotate, target
from .omni_v12_orbit_fits import OUT, check
from .omni_v12_polar import DATA, POLAR, Harmonics
from .omni_v12_replication import SEEDS


class LocalPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Harmonics(read(DATA / "motor_color.json"))
        self.body = Body()
        self.history = 3
        self.axes = 2
        self.last = None

    def commands(self, z, g, h):
        if self.last is not None:
            z[:, :2] = torch.where(z[:, 7:] < 250, self.last[:, :2], z[:, :2])
        self.last = z
        r = basis(z)
        p = local(z, g, r)
        obs = current(p, rotate(h, r) * 5)
        goal = target(p, torch.ones(len(z), 1))
        emb, _ = self.body.direct(obs, goal)
        return rotate(self.body.mean(emb).view(-1, 6, 2) / 5, r.transpose(1, 2))


def encode_frames(encoder, frames):
    import cv2

    batch = np.asarray(frames)
    if batch.ndim == 5:
        batch = batch[:, -1]
    if batch.ndim != 4 or batch.shape[-1] != 3 or batch.dtype != np.uint8:
        raise ValueError((batch.shape, batch.dtype))
    small = np.stack([cv2.resize(im, (112, 112), interpolation=cv2.INTER_AREA) for im in batch])
    return encoder(torch.from_numpy(small))


class BatchActor:
    """Images are the only simulator inputs. Three past issued commands are retained."""

    def __init__(self, model, commit=3):
        self.model = model.eval()
        self.commit = commit
        self.steps = 0
        self.pending = None
        self.history = None
        self.goal = None
        self.timings = []
        self.outputs = []
        self.initial_hash = None
        self.goal_hash = None

    def set_env(self, env):
        pass

    @torch.inference_mode()
    def get_action(self, infos):
        if self.steps % self.commit == 0:
            tic = time.perf_counter()
            rgb = infos["pixels"]
            if self.steps == 0:
                self.initial_hash = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
                goal = infos["goal"]
                self.goal_hash = hashlib.sha256(np.ascontiguousarray(goal).tobytes()).hexdigest()
                self.goal = encode_frames(self.model.encoder, goal)
                self.history = torch.zeros(len(rgb), self.model.history, self.model.axes)
            z = encode_frames(self.model.encoder, rgb)
            self.pending = self.model.commands(z, self.goal, self.history)[:, : self.commit].clamp(-1, 1)
            if not self.pending.isfinite().all():
                raise RuntimeError("Nonfinite command")
            self.timings.append(1000 * (time.perf_counter() - tic))
        u = self.pending[:, self.steps % self.commit]
        self.history = torch.cat([self.history[:, 1:], u[:, None]], 1)
        self.steps += 1
        issued = u.contiguous().numpy().copy()
        self.outputs.append(issued.copy())
        return issued


def revision(repo, expected):
    found = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if found != expected:
        raise ValueError(f"Unexpected checkout in {repo}")
    subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "."], check=True)
    return found


def run(a):
    import cv2
    import stable_worldmodel as swm
    from omegaconf import OmegaConf, open_dict

    from fiber.data import FILE_NAMES, Archive

    from .omni_v10_clear_lewm_strict import _import_clear_lewm

    cv2.setNumThreads(1)
    task = a.task
    if task != "pusht":
        raise ValueError("PushT only")
    root = ROOT / task
    official = a.smoke == 0
    if official:
        if a.fit not in SEEDS:
            raise ValueError("Use only the new training runs for the published manifests")
        check()
        name = f"full_s{a.fit}"
        base = OUT
        model_path = base / name / "weights.pt"
        if file_digest(model_path) != read(base / "weights.json")["fits"]["locked_v1/" + name]:
            raise RuntimeError("Unregistered fit")
        out = base / "reference" / name / f"strict_eval{a.seed}"
    else:
        if a.fit != 0 or not 1 <= a.smoke <= 96:
            raise ValueError("Smoke uses seed zero on development episodes only")
        model_path = POLAR / "moving_s0" / "weights.pt"
        out = POLAR / "adapter_dev" / f"{a.smoke}_s{a.seed}_{a.tag}"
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
            _, rows = panel(db, parts, manifest, "dev", index["splits"]["dev"], a.seed)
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
    spec_fit = ck["spec"]
    args = spec_fit["args"]
    if (
        args["seed"] != a.fit
        or args["predict"] != 0.65
        or spec_fit["source"] != file_digest(Path(__file__).with_name("omni_v12_orbit.py"))
    ):
        raise ValueError("Mismatched local frame fit")
    policy_model = LocalPolicy()
    policy_model.body.load_state_dict(ck["state"])
    policy = BatchActor(policy_model)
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
    verify_archive = data.file_sha256 if fp["kind"] == "file-sha256" else data.metadata_fingerprint
    if verify_archive(path) != fp["value"]:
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
        model_code=file_digest(Path(__file__).with_name("omni_v12_orbit.py")),
        local_code=file_digest(Path(__file__).with_name("omni_v12_polar.py")),
        index=file_digest(index_path),
        manifest=file_digest(src),
        dataset=fp,
        clear=repo,
        upstream=lewm,
        packages=packages,
        policy="local frame full with self in goal, direct, no prehistory",
        commit=3,
        budget=spec.eval_budget,
        device="cpu",
        count=len(pairs),
        normalization="action-calibrated color moments, object frame from second and third harmonics",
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
    p.add_argument("--task", choices=["pusht"], default="pusht")
    p.add_argument("--fit", type=int, required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 42], required=True)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--tag", default="first")
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--upstream", type=Path, default=Path("scratch/v12_official/le-wm"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    run(p.parse_args())
