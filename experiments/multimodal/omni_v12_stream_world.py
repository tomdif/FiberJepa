"""Run the original full search as a streaming policy inside the CLEAR World.

One state per instance, a common checkpoint, a fixed search budget for
each decision, and no access to simulator internals. Development checks
replay the same image observations through the original episode function.
"""

import argparse
import fcntl
import hashlib
import importlib.metadata
import resource
import time
from pathlib import Path

import numpy as np
import torch

from . import omni_v10_clear_lewm_strict as base
from . import omni_v12_reference as ref
from . import omni_v12_streaming as stream
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_evaluate import panel

WEIGHT = "0bfdcf569d89c9db2d4867c0314bf6554804f00cf95dce9cd3c61b49465dcf96"
CHECKPOINT = Path("models/multimodal/fiber_v10_clear_excluded_s0.pt")
SPLIT = CHECKPOINT.with_suffix(".train_split.json")

KINDS = ["full"]
WIDTH = 320


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


class Recording:
    def __init__(self, frames, hit):
        self.hit = hit
        self.frames = iter(frames)
        self.tape = []

    def render(self):
        return next(self.frames).copy()

    def step(self, u):
        self.tape.append(u.tolist())
        return None, None, len(self.tape) == self.hit, False, None


class Lanes:
    """The official World stops advancing finished environments. Skip
    inference there and zero-pad those masked outputs. This scheduler
    never sends a completion flag or reward to a live stream.
    """

    def __init__(self, world, policy, n):
        self.world = world
        self.policy = policy
        self.first = np.zeros(n, dtype=np.int64)

    def set_env(self, env):
        pass

    def collect(self):
        if self.policy.steps:
            done = np.array(self.world.terminateds, dtype=bool)
            assert done.shape == self.first.shape and not np.asarray(self.world.truncateds).any()
            self.first[(self.first == 0) & done] = self.policy.steps

    def get_action(self, infos):
        self.collect()
        return self.policy.issue(infos["pixels"], infos["goal"], self.first == 0)


class Agent:
    def __init__(self, net, ssl, axes, seed, check):
        self.axes = axes
        self.seed = seed
        self.check = check
        self.reference = base.ClearStrictShortHopPlanner(net, ssl, k_samples=WIDTH)
        self.planner = stream.Streaming(self.reference)
        self.steps = 0
        self.outputs = []
        self.events = []
        self.timings = []

    @torch.inference_mode()
    def issue(self, rgb, goal, live):
        tic = time.monotonic()
        current = rgb
        if current.ndim == 5:
            current = current[:, -1]
        n = len(current)
        if self.steps == 0:
            self.initial_hash = digest(rgb)
            self.goal_hash = digest(goal)
            self.goals = (goal[:, -1] if goal.ndim == 5 else goal).copy()
            assert self.goals.shape == current.shape and current.shape[1:] == (224, 224, 3)
            self.ids = [self.seed * 10000 + i for i in range(n)]
            self.states = [torch.Generator(device="cuda").manual_seed(r).get_state() for r in self.ids]
            self.queue = [[] for _ in range(n)]
            self.streams = [
                self.planner.stream(current[i].copy(), self.goals[i], self.axes, 50, self.ids[i])
                for i in range(n)
            ]
            self.pictures = [[] for _ in range(n)]
        result = []
        save = torch.cuda.get_rng_state()
        try:
            for i in range(n):
                if not live[i]:
                    result.append(np.zeros(self.axes, dtype=np.float32))
                    continue
                if not self.queue[i]:
                    torch.cuda.set_rng_state(self.states[i])
                    g = self.streams[i]
                    x = current[i].copy()
                    if self.check:
                        self.pictures[i].append(x)
                    u, h, w = next(g) if not self.steps else g.send(x)
                    self.states[i] = torch.cuda.get_rng_state()
                    assert w == WIDTH and 1 <= len(u) <= 4 and 2 <= h <= 8
                    self.events.append(
                        dict(i=i, step=self.steps, commands=len(u), horizon=h, width=w, image=digest(x))
                    )
                    self.queue[i].extend(u)
                result.append(self.queue[i].pop(0))
        finally:
            torch.cuda.set_rng_state(save)
        u = np.stack(result)
        assert u.shape == (n, self.axes) and np.isfinite(u).all() and abs(u).max() <= 1.0
        self.outputs.append(u.copy())
        self.steps += 1
        self.timings.append((time.monotonic() - tic) * 1000)
        if self.steps in (1, 10, 25, 40, 50):
            print(
                "commands",
                self.steps,
                "decisions",
                len(self.events),
                "query_s",
                round(sum(self.timings) / 1000, 1),
                flush=True,
            )
        return u

    @torch.inference_mode()
    def verify(self, first):
        assert 1 <= self.steps <= 50 and (self.steps == 50 or np.all(first > 0))
        assert all(first[i] or not q for i, q in enumerate(self.queue))
        for g in self.streams:
            g.close()
        if not self.check:
            return []
        result = []
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for i, pictures in enumerate(self.pictures):
                env = Recording(pictures, int(first[i]))
                torch.cuda.manual_seed(self.ids[i])
                ok, at, actions = self.reference.run_episode(env, self.goals[i], self.axes, 50, self.ids[i])
                assert ok == bool(first[i]) and at == first[i] and next(env.frames, None) is None
                tape = np.asarray(actions, dtype=np.float32)
                actual = np.stack(self.outputs)[: int(first[i] or 50), i]
                np.testing.assert_array_equal(tape, actual)
                result.append(dict(i=i, decisions=len(pictures), replay=digest(tape), issued=digest(actual)))
        return result


def run(a):
    import cv2
    import stable_worldmodel as swm
    from omegaconf import OmegaConf, open_dict

    from fiber.data import FILE_NAMES, Archive

    from .omni_v10_clear_lewm_strict import _import_clear_lewm

    cv2.setNumThreads(1)
    task = a.task
    root = ROOT / task
    official = a.smoke == 0
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.26)
    model_path = CHECKPOINT
    split = read(SPLIT)
    label = "strict" if official else f"dev{a.smoke}"
    out = ROOT / "stream_world" / label / a.kind / task / f"eval_{a.seed}"
    out.mkdir(exist_ok=True, parents=True)
    f = (out / ".lock").open("a")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index_path = root / "index.json"
    index = read(index_path)
    src = a.clear / "manifests" / "v0.9" / task / f"strict-seed{a.seed}-n100.json"
    repo = ref.revision(a.clear, "18275b66b26899ea451ecdfacf4710a7c3062e5c")
    lewm = ref.revision(a.upstream, "8edfeb336732b5f3ce7b8b210d0ba370a09e2cac")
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
            _, rows = panel(
                db, parts, manifest, "dev", read(ROOT / "fresh" / (task + ".json"))["episode"][:32], a.seed
            )
            pairs = rows[: a.smoke]
            column = data.episode_column(db._f)
            for pair in pairs:
                pair["start_step"] = int(pair["start_row"] - db._f["ep_offset"][pair["episode_id"]])
                if int(db._f[column][pair["start_row"]]) != pair["episode_id"]:
                    raise ValueError("Mismatch")
        finally:
            db.close()
    train = split[task]["train_episodes"]
    assert not set(train).intersection(x["episode_id"] for x in pairs)
    assert len(pairs) == (100 if official else a.smoke)
    net, ssl, digest, params = base.load_world_module(model_path, torch.device("cuda"))
    assert digest == WEIGHT
    for k, group in split.items():
        assert (
            hashlib.sha256(np.asarray(group["train_episodes"], dtype="<i4").tobytes()).hexdigest()
            == params["train_split_sha256"][k]
        )
    with Archive(task, root=a.data) as db:
        axes = int(db.act.shape[-1])
    policy = Agent(net, ssl, axes, a.seed, not official)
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
    assert packages["stable-worldmodel"] == "0.1.0"
    meta = dict(
        task=task,
        kind=a.kind,
        seed=a.seed,
        split=label,
        model=digest,
        episodes=file_digest(SPLIT),
        source=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(base=base, reference=ref, streaming=stream).items()
        },
        index=file_digest(index_path),
        manifest=file_digest(src),
        dataset=fp,
        clear=repo,
        upstream=lewm,
        packages=packages,
        device=torch.cuda.get_device_name(),
        axes=axes,
        budget=50,
        commit=[1, 2, 4],
        width=WIDTH,
        rounds=3,
        seeds="eval_seed * 10000 + batch_index for the flow and CEM streams separately",
        n=len(pairs),
        primary="Original frozen v10 full CEM at 320 proposals per decision. Official evaluation uses all 100 simultaneous instances with up to 50 commands. Zero-padding applies only to finished lanes masked out by the upstream runner. Development checks require identical replay through the original run_episode.",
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
        lanes = Lanes(world, policy, len(pairs))
        world.set_policy(lanes)
        results = world.evaluate(
            dataset=dataset,
            start_steps=[x["start_step"] for x in pairs],
            goal_offset=spec.goal_offset,
            eval_budget=spec.eval_budget,
            episodes_idx=[x["episode_id"] for x in pairs],
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        )
        lanes.collect()
        assert np.array_equal(lanes.first > 0, np.asarray(results["episode_successes"], dtype=bool))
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
    checks = policy.verify(lanes.first)
    actions = np.stack(policy.outputs)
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
        checks=checks,
        first_hits=lanes.first.tolist(),
        total_forecast_steps=sum(e["horizon"] * e["width"] * 3 for e in policy.events),
        action_sha=hashlib.sha256(actions.tobytes()).hexdigest(),
        actions=actions.tolist(),
        events=policy.events,
        peak_gpu=torch.cuda.max_memory_allocated(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scores=[
            dict(episode=x["episode_id"], start=x["start_row"], goal=x["goal_row"], success=bool(win))
            for x, win in zip(pairs, wins, strict=True)
        ],
    )
    save_json(out / "score.json", receipt)
    print(
        "completed",
        task,
        a.seed,
        a.kind,
        receipt["wins"],
        len(pairs),
        round(receipt["wall_s"], 2),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=base.DOMAINS, default="cube")
    p.add_argument("--kind", choices=KINDS, required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 42], required=True)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--upstream", type=Path, default=Path("scratch/v12_official/le-wm"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    run(p.parse_args())
