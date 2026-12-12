"""Custom image policy in the pinned CLEAR-LeWM v1 task and history evaluators.

This runner supplies the external policy in place of the release's checkpoint loader.
It uses the original manifests, official runtime hashes, causal history and unmodified
task predicates. No latent or observation normalizer is fitted using evaluation data.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time

import cv2
import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf, open_dict

from fiber.data import DEFAULT_PREFIX, EVAL_SEEDS, FILE_NAMES, SEEDS
from fiber.evaluate import Observations, plan_observed, save_result, sha
from scripts.restricted import BASE, CLEAR, ROOT, workspace

sys.path.insert(0, str(ROOT / "research/CLEAR-LeWM"))
from clear_lewm import evaluation_runtime as hooks
from clear_lewm import manifests
from clear_lewm import runner as core
from clear_lewm.datasets import sample_rows, valid_pairs

OUT = ROOT / "results" / "clear"
LEWM = ROOT / "research/le-wm"


def spec(task):
    return json.loads((BASE / f"{task}_{DEFAULT_PREFIX[task]}.json").read_text())


def dev_pairs(task, protocol, n):
    """Use only validation episodes and apply the same upstream selection predicates."""
    clean = spec(task)
    with h5py.File(ROOT / "data" / FILE_NAMES[task], "r") as f:
        starts, goals, eps, steps = valid_pairs(f, protocol.goal_offset)
        mask = np.isin(eps[starts], clean["validation"])
        starts, goals = starts[mask], goals[mask]
        diag = manifests.pair_diagnostics(f, task, starts, goals)
        ok = ~manifests._criterion_initial_success(diag, task, protocol)
        if task == "tworoom":
            prefix = manifests.tworoom_invalid_transition_prefix(f)
            ok &= manifests.tworoom_source_window_clean(prefix, starts, goals)
            for key in ["cross_room", "start_clear", "goal_clear"]:
                ok &= diag.extras[key]
        n = min(n, len(np.unique(eps[starts[ok]])))
        a = sample_rows(starts[ok], eps, num_eval=n, seed=47897, mode="episode-balanced")
    assert n and len(a) == n
    return [
        dict(
            pair_id=i,
            episode_id=int(eps[j]),
            start_step=int(steps[j]),
            start_row=int(j),
            goal_row=int(j + protocol.goal_offset),
            initial_success=False,
        )
        for i, j in enumerate(a)
    ]


def build(task, seed, variant, level, device):
    from fiber.grid import GridPolicy
    from fiber.neural import NeuralPolicy
    from fiber.posterior import PosteriorPush
    from fiber.reach import ReachPolicy
    from fiber.room import RoomPolicy, load

    with workspace():
        if task == "tworoom":
            if variant == "room":
                name = f"models/room_{seed}.pt"
                policy = RoomPolicy(load(name))
                policy.meta.update(seed=seed, ckpt=sha(name))
            else:
                policy = GridPolicy(
                    f"models/grid_tworoom_{seed}.pt",
                    mode="geometry" if variant == "geometry" else "fiber",
                )
        elif task == "reacher":
            policy = ReachPolicy(f"models/reach_{seed}.pt", device="cpu", landing=True)
        elif task == "cube":
            policy = NeuralPolicy(f"models/neural_cube_{seed}.pt", device=device)
        else:
            assert task == "pusht"
            policy = PosteriorPush(
                f"models/push_{seed}.pt",
                f"models/contact_{seed}.pt",
                hidden=None,
                weight=0.0,
                flow=f"models/path_{seed}.pt",
                device=device,
                n=256,
                iters=12,
                rank=64,
                schedule=[25],
                commit=25,
                sweep=True,
                risk=1.0,
                rate=1.0,
                direct=True,
            )
        return policy


class Agent:
    """The runner manages observations. The actual policy gets pixels and past actions."""

    def __init__(self, agent, world, n, batch, seed):
        self.agent = agent
        self.world = world
        self.n = n
        self.batch = batch
        self.memory = [None] * n
        self.t = 0
        self.first = np.zeros(n, dtype=int)
        self.past = []
        self.log = []
        self.seed = seed

    def set_env(self, env):
        assert env.num_envs == self.n
        self.action_dim = int(env.single_action_space.shape[0])

    def tick(self):
        if self.world.terminateds is not None and self.t:
            done = np.asarray(self.world.terminateds, dtype=bool)
            self.first[done & (self.first == 0)] = self.t

    def get_action(self, info, **kw):
        self.tick()
        if self.t % 25 == 0:
            hist = info["action"].copy().reshape(self.n, 5, self.action_dim)
            if self.t:
                ids = self.first == 0
                ref = np.stack(self.log[-5:], 1)
                assert np.array_equal(hist[ids], ref[ids])
            self.past.append(hashlib.sha256(hist[self.first == 0].tobytes()).hexdigest())
            self.queue = np.zeros((self.n, 25, self.action_dim), np.float32)
            live = np.flatnonzero(self.first == 0)
            for k in range(0, len(live), self.batch):
                j = live[k : k + self.batch]
                inp = Observations(
                    info["pixels"][j, -1].copy(),
                    info["goal"][j, -1].copy(),
                    hist[j].copy(),
                    bool(self.t),
                )
                assert np.isfinite(inp.history).all() and inp.current.shape == inp.goal.shape == (
                    len(j),
                    224,
                    224,
                    3,
                )
                plan = plan_observed(self.agent, inp, self.memory, j)
                assert plan.shape == (len(j), 25, self.action_dim) and np.isfinite(plan).all()
                self.queue[j] = plan
        a = self.queue[:, self.t % 25].copy()
        a[self.first > 0] = 0.0
        self.log.append(a)
        self.t += 1
        return a


@torch.inference_mode()
def evaluate(task, level, train, ev, variant, dev, batch, device, tag):
    mode = "dev" if dev else "manifest"
    filename = OUT / mode / task / f"{tag}_{level}_s{train}_e{ev}.json"
    if filename.exists():
        prev = json.loads(filename.read_text())
        assert (
            prev["variant"],
            prev["batch"],
            prev["train_seed"],
            prev["eval_seed"],
            prev["task"],
            prev["level"],
        ) == (variant, batch, train, ev, task, level)
        assert dev or (prev["evaluator"] == sha(__file__) and prev["n"] == 100)
        print("already scored", filename, flush=True)
        return
    platform = core.require_official_stable_worldmodel()
    identity = hooks.tree_provenance()
    mpath = CLEAR / task / f"{level}-seed{ev}-n100.json"
    m = core.load_manifest(mpath)
    pr = core.protocol_from_dict(m["protocol"], strict=True)
    assert (
        m["seed"] == ev
        and m["task"] == task
        and pr.name == level
        and pr.success_mode == "task-sustained"
    )
    assert pr.goal_offset == 25 and pr.eval_budget == 50
    source = ROOT / "data" / FILE_NAMES[task]
    fingerprint = m["dataset"]["fingerprint"]
    assert (
        fingerprint["kind"] == "metadata-sha256"
        and core.metadata_fingerprint(source) == fingerprint["value"]
    )
    pairs = dev_pairs(task, pr, dev) if dev else m["pairs"]
    n = len(pairs)
    assert n == 100 if not dev else n <= dev
    assert all(not r["initial_success"] for r in pairs)
    episodes = [r["episode_id"] for r in pairs]
    start = [r["start_step"] for r in pairs]
    assert len(set(episodes)) == n
    restriction = {}
    for file in sorted(BASE.glob(task + "_*.json")):
        split = json.loads(file.read_text())
        assert set(episodes).isdisjoint(split["training"])
        if not dev:
            assert set(episodes) <= set(split["excluded_ids"])
        restriction[file.name] = dict(
            count=len(split["training"]), digest=split["training_sha"], split=sha(file)
        )
    assert len(restriction) == (2 if task == "pusht" else 1)
    print(filename, n, "panel", sha(mpath)[:16], "verified", flush=True)
    core._seed_everything(ev, cpu_threads=1)
    cv2.setNumThreads(1)
    cfg = core._compose_config(task, LEWM)
    with open_dict(cfg):
        cfg.eval.num_eval = n
        cfg.eval.goal_offset_steps = 25
        cfg.eval.eval_budget = 50
        cfg.world.num_envs = n
        cfg.world.max_episode_steps = 100
        cfg.seed = ev
    policy = build(task, train, variant, level, device)
    data = swm.data.HDF5Dataset(path=source, keys_to_cache=cfg.dataset.keys_to_cache)
    history = hooks.history_spec(1, 5, int(cfg.plan_config.action_block))
    guard = hooks.ReacherTerminationAudit() if task == "reacher" else None
    start_time = time.monotonic()
    world = swm.World(**cfg.world, image_shape=(224, 224))
    try:
        core._install_task_success(world, task, pr)
        agent = Agent(policy, world, n, batch, ev)
        wrapped, window, records = hooks.wrap_history(
            agent, True, data, episodes, start, history, "nan"
        )
        world.set_policy(wrapped)
        if guard:
            guard.record["gate_at_evaluate_start"] = guard.gate_state(world)
        begin = time.monotonic()
        raw = world.evaluate(
            dataset=data,
            start_steps=start,
            goal_offset=25,
            eval_budget=50,
            episodes_idx=episodes,
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
            video=None,
        )
        elapsed = time.monotonic() - begin
        agent.tick()
        if guard:
            guard.record["gate_at_evaluate_end"] = guard.gate_state(world)
            assert guard.ok()
    finally:
        if guard:
            guard.close()
        world.close()
    ok = np.asarray(raw["episode_successes"], bool)
    assert np.array_equal(ok, agent.first > 0)
    assert np.isclose(raw["success_rate"], 100 * ok.mean())
    routes = core.topology_audit_records() if task == "tworoom" else []
    assert not routes or len(routes) == n
    x = np.stack(agent.log, 1)
    rows = records()
    for j, (r, pair) in enumerate(zip(rows, pairs)):
        assert r["episode"] == episodes[j] and r["start_step"] == start[j]
        u = x[j, : agent.first[j] or 50]
        r.update(
            pair_index=j,
            start_row=pair["start_row"],
            success=bool(ok[j]),
            first_hit=int(agent.first[j]),
            actions=u.tolist(),
            actions_sha=hashlib.sha256(u.tobytes()).hexdigest(),
        )
    sources = {str(f.relative_to(ROOT)): sha(f) for f in (ROOT / "fiber").glob("*.py")}
    out = dict(
        task=task,
        variant=variant,
        mode=mode,
        level=level,
        n=n,
        batch=batch,
        train_seed=train,
        eval_seed=ev,
        elapsed=elapsed,
        with_setup=time.monotonic() - start_time,
        policy=policy.meta,
        manifest=sha(mpath) if not dev else None,
        success=float(100 * ok.mean()),
        successes=int(ok.sum()),
        commit=25,
        protocol=pr.to_dict(),
        mean_actions=float(np.where(ok, agent.first, 50).mean()),
        first_plan=int(((agent.first <= 25) & ok).sum()),
        dataset=fingerprint,
        training=restriction,
        history=window,
        history_digests=agent.past,
        terminated_gate=guard.record if guard else None,
        routes=routes,
        outcomes=rows,
        evaluator=sha(__file__),
        sources=sources,
        upstream=identity,
        stable_worldmodel=platform["status"],
        normalization="all learned scales estimated on restricted training episodes only",
    )
    save_result(filename, core._json_safe(out))
    print("verified", filename, score_text(out), flush=True)


def score_text(out):
    return f"{out['successes']}/{out['n']} first {out['first_plan']} mean {out['mean_actions']:.3f} actions, {out['elapsed']:.1f}s"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["cube", "pusht", "reacher", "tworoom"])
    p.add_argument("--dev", type=int, default=0)
    p.add_argument(
        "--level", nargs="+", choices=["strict", "moderate"], default=["strict", "moderate"]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--ev", type=int, nargs="+", default=list(EVAL_SEEDS))
    p.add_argument("--variant", default="standard")
    p.add_argument("--tag", default="base")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--device", default="cuda")
    o = p.parse_args()
    if o.dev:
        assert o.ev == [0] and o.dev > 0
    else:
        assert o.batch == 1 and set(o.ev) == set(EVAL_SEEDS)
    for level in o.level:
        for train in o.seeds:
            for ev in o.ev:
                evaluate(o.task, level, train, ev, o.variant, o.dev, o.batch, o.device, o.tag)
                gc.collect()
