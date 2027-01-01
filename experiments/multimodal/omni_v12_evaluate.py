"""Evaluate goal-conditioned policies on disjoint CLEAR-style development panels.

Only the evaluator handles simulator data, task success and diagnostics. Each
controller receives RGB and its past commands, with no access to the simulator.
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .omni_v11_clear_paired25 import cube_start, digest
from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import DirectJEPA


def panel(db, parts, ref, split, episodes, seed):
    datasets, manifests, protocols, _ = parts
    spec = protocols.protocol_from_dict(ref["protocol"], strict=True)
    f = db._f
    if split == "official":
        pairs = ref["pairs"]
    else:
        from clear_lewm.tasks import pair_diagnostics

        s, g, e, _ = datasets.valid_pairs(f, spec.goal_offset)
        keep = np.isin(e[s], episodes)
        s, g = s[keep], g[keep]
        diag = pair_diagnostics(f, db.task, s, g)
        valid = ~manifests._criterion_initial_success(diag, db.task, spec)
        if spec.min_difficulty.get(db.task) is not None:
            valid &= manifests._criterion_difficulty(diag, db.task, spec) >= spec.min_difficulty[db.task]
        n = min(len(np.unique(e[s[valid]])), 256)
        choices = datasets.sample_rows(s[valid], e, num_eval=n, seed=seed, mode=spec.sampling)
        pairs = [
            dict(start_row=int(i), goal_row=int(i + spec.goal_offset), episode_id=int(e[i]))
            for i in np.random.default_rng(seed + 92).permutation(choices)
        ]
    if set(p["episode_id"] for p in pairs) - set(episodes):
        raise ValueError("Unapproved episode")
    return spec, pairs


def restore_start(db, env, pair, seed, folder, configure):
    np.random.seed(seed)
    if db.task == "cube":
        env.np_random = np.random.default_rng(seed)
    goal = configure(db, env, pair["start_row"], pair["goal_row"], seed)
    if db.task == "cube":
        # Reuse the exact same integration snapshot and initial rendered observation.
        fname = folder / f"cube_{pair['start_row']}_{seed}.npz"
        if fname.exists():
            with np.load(fname, allow_pickle=False) as z:
                snapshot = (z["pose"], z["integration"], z["rgb"])
        else:
            snapshot = None
        snapshot, state, view = cube_start(env, snapshot)
        if not fname.exists():
            data = io.BytesIO()
            np.savez_compressed(data, pose=snapshot[0], integration=snapshot[1], rgb=snapshot[2])
            tmp = fname.with_suffix(".tmp")
            tmp.write_bytes(data.getvalue())
            tmp.replace(fname)
    else:
        state = np.array(env._get_obs())
        view = env
    if getattr(env, "_clear_lewm_hold_count", 0) != 0:
        raise RuntimeError("Uncleared hold counter")
    return view, goal, digest(view.render().tobytes() + goal.tobytes() + state.tobytes())


class VisualAgent:
    def __init__(self, model, device, commit=3, gain=1.0, blend=0.0):
        self.model = model.eval()
        self.device = device
        self.commit = commit
        self.gain = gain
        self.blend = blend
        if not 1 <= commit <= model.chunk or not 0 <= blend <= 1:
            raise ValueError("Invalid chunk execution parameters")

    def encode(self, rgb):
        import cv2

        im = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_AREA)
        return self.model.encoder(torch.from_numpy(im)[None].to(self.device))

    @torch.inference_mode()
    def reset(self, goal):
        self.goal = self.encode(goal)
        self.prev = np.zeros((self.model.history, self.model.axes), np.float32)
        self.old = None

    @torch.inference_mode()
    def decide(self, rgb):
        z = self.encode(rgb)
        pred = self.model.commands(z, self.goal, torch.from_numpy(self.prev)[None].to(self.device))
        plan = pred[0].cpu().numpy()
        if self.old is not None and self.blend:
            n = len(self.old)
            plan[:n] = (1 - self.blend) * plan[:n] + self.blend * self.old
        self.old = plan[self.commit :].copy()
        actions = np.clip(plan[: self.commit] * self.gain, -1, 1)
        if not np.isfinite(actions).all():
            raise RuntimeError("Non-finite action")
        self.prev = np.concatenate([self.prev, actions])[-self.model.history :]
        return actions


def run_episode(view, env, goal, policy, budget, task):
    """Success and object movement are measured here and never passed to the policy."""
    policy.reset(goal)
    actions = []
    durations = []
    success = False
    if task == "cube":

        def obj():
            return np.asarray(env.data.joint("object_joint_0").qpos[:3]).copy()

        p0 = obj()
        target = np.array(env.data.mocap_pos[env._cube_target_mocap_ids[0]])
        distances = [float(np.linalg.norm(p0 - target))]
        movement = [0.0]
    while len(actions) < budget and not success:
        pixels = view.render()
        begin = time.perf_counter()
        commands = policy.decide(pixels)
        durations.append(1000 * (time.perf_counter() - begin))
        for u in commands[: budget - len(actions)]:
            _, _, done, truncated, _ = view.step(u.astype(np.float64))
            actions.append(u.tolist())
            if task == "cube":
                p = obj()
                distances.append(float(np.linalg.norm(p - target)))
                movement.append(float(np.linalg.norm(p - p0)))
            if truncated:
                raise RuntimeError("Unexpected truncation")
            if done:
                success = True
                break
    result = dict(solved=success, hit=len(actions) if success else 0, actions=actions, ms=durations)
    if task == "cube":
        result.update(
            initial_m=distances[0], best_m=min(distances), last_m=distances[-1], moved_m=max(movement)
        )
    return result


def summarize(rows):
    if not rows:
        return dict(n=0)
    n = len(rows)
    wins = sum(r["solved"] for r in rows)
    out = dict(
        n=n,
        wins=wins,
        sr=round(100 * wins / n, 2),
        hit_by_25=sum(0 < r["hit"] <= 25 for r in rows),
        p95_query_ms=round(float(np.percentile([x for r in rows for x in r["ms"]], 95)), 3),
    )
    if "initial_m" in rows[0]:
        out["moved_1cm"] = sum(r["moved_m"] >= 0.01 for r in rows)
        out["best_dist_median"] = round(float(np.median([r["best_m"] for r in rows])), 4)
    return out


def evaluate(a, agent_factory=VisualAgent):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import close_env, make_env

    from .omni_v10_clear_lewm_strict import _configure_pair, _import_clear_lewm

    cv2.setNumThreads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    lock = (a.out / ".eval.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index = json.loads(a.index.read_text())
    task = index["task"]
    dev = torch.device(a.device)
    ck = torch.load(a.model, map_location="cpu", weights_only=True)
    if ck["meta"]["index_sha256"] != file_digest(a.index):
        raise ValueError("Mismatched train/eval provenance")
    model = DirectJEPA(**ck["cfg"])
    model.load_state_dict(ck["state"])
    actor = agent_factory(
        model.to(dev, memory_format=torch.channels_last).eval(), dev, a.commit, a.gain, a.blend
    )
    parts = _import_clear_lewm(a.clear)
    src = a.clear / "manifests" / "v0.9" / task / f"{a.mode}-seed{a.seed}-n100.json"
    if file_digest(src) != index["manifest_digests"][src.name]:
        raise ValueError("Manifest changed")
    ref = parts[1].load_manifest(src)
    db = Archive(task, root=a.data)
    env = make_env(task)
    try:
        fp = ref["dataset"]["fingerprint"]
        check = parts[0].file_sha256 if fp["kind"] == "file-sha256" else parts[0].metadata_fingerprint
        if check(db.path) != fp["value"]:
            raise ValueError("Dataset changed")
        train = set(index["splits"]["train"])
        allowed = index["splits"].get(a.split, [p["episode_id"] for p in ref["pairs"]])
        if train.intersection(allowed):
            raise RuntimeError("Split overlap")
        spec, pairs = panel(db, parts, ref, a.split, allowed, a.seed)
        if len(pairs) < a.count or a.count < 1:
            raise ValueError(f"Requested {a.count} pairs with {len(pairs)} available")
        shim = SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)]))
        parts[3]._install_task_success(shim, task, spec)
        cache = a.index.parent / "resets" / f"{a.split}_{a.mode}_{a.seed}"
        cache.mkdir(parents=True, exist_ok=True)
        guard = (cache / ".snapshot.lock").open("a")
        fcntl.flock(guard, fcntl.LOCK_EX)
        meta = dict(
            task=task,
            split=a.split,
            mode=a.mode,
            seed=a.seed,
            budget=a.budget,
            controller=agent_factory.__name__,
            commit=a.commit,
            gain=a.gain,
            blend=a.blend,
            model_sha=file_digest(a.model),
            index_sha=file_digest(a.index),
            manifest_sha=file_digest(src),
            eval_sha=file_digest(Path(__file__)),
            device=a.device,
            weights=str(a.model),
        )
        key = digest(json.dumps(meta, sort_keys=True).encode())
        rows = []
        for i, pair in enumerate(pairs[: a.count]):
            fname = a.out / f"task_{i:03}.json"
            reset_seed = a.seed * 10000 + i
            if fname.exists():
                row = json.loads(fname.read_text())
                if row["key"] != key or row["pair"] != pair:
                    raise ValueError(f"Attempt to mix experiments in {a.out}")
            else:
                view, goal, identity = restore_start(db, env, pair, reset_seed, cache, _configure_pair)
                row = run_episode(view, env, goal, actor, a.budget, task)
                row.update(key=key, pair=pair, reset_hash=identity, seed=reset_seed)
                save_json(fname, row)
            rows.append(row)
            if i == 0 or (i + 1) % 8 == 0 or i == a.count - 1:
                rates = summarize(rows)
                print(a.out, rates, flush=True)
                save_json(
                    a.out / "summary.json",
                    dict(meta=meta, key=key, summary=rates, requested=a.count, complete=i + 1 == a.count),
                )
    finally:
        close_env(env)
        db.close()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--index", type=Path, default=Path("results/multimodal/omni_v12/cube/index.json"))
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    p.add_argument("--split", choices=["dev", "confirm", "official"], default="dev")
    p.add_argument("--mode", choices=["strict", "moderate"], default="strict")
    p.add_argument("--budget", type=int, choices=[25, 50], default=50)
    p.add_argument("--seed", type=int, choices=[0, 1, 42], default=0)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--commit", type=int, default=3)
    p.add_argument("--gain", type=float, default=1.0)
    p.add_argument("--blend", type=float, default=0.0)
    p.add_argument("--device", default="cpu")
    return p


if __name__ == "__main__":
    evaluate(parser().parse_args())
