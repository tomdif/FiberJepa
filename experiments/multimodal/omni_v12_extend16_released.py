"""Shared 16x model under the released LeWM evaluation rules.

Starts are drawn exactly as the released eval.py draws them: a seeded choice
over every valid row of the released dataset, training episodes included.
The success test is the environment's own. Nothing from CLEAR is installed.
The policy loop and checkpoints are those of omni_v12_extend16_clear.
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
from . import omni_v12_cadence_clear as cadence
from . import omni_v12_context_actions as context
from . import omni_v12_integral as shared
from . import omni_v12_integral_eval as direct
from . import omni_v12_reference as ref
from . import omni_v12_stream_world as stream
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_evaluate import panel

Lanes = stream.Lanes
digest = stream.digest


from . import omni_v12_dense_clear as previous
from . import omni_v12_extend16_fit as extend

history_for = previous.history_for
preflight = previous.preflight
pad = previous.pad
OUT = extend.ROOT.parent / "released"


def draw(dataset, seed, n, offset):
    """The sampling lines of the released eval.py."""
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode = np.ravel(dataset.get_col_data(col))
    step = np.ravel(dataset.get_col_data("step_idx"))
    _, inverse = np.unique(episode, return_inverse=True)
    length = np.zeros(inverse.max() + 1, np.int64)
    np.maximum.at(length, inverse, step + 1)
    valid = np.nonzero(step <= (length - offset - 1)[inverse])[0]
    g = np.random.default_rng(seed)
    rows = np.sort(valid[g.choice(len(valid) - 1, size=n, replace=False)])
    got = dataset.get_row_data(rows)
    return [
        dict(episode_id=int(e), start_step=int(t), start_row=int(r), goal_row=int(r) + offset)
        for e, t, r in zip(np.ravel(got[col]), np.ravel(got["step_idx"]), rows, strict=True)
    ]


def load(fit, steps):
    if steps == 0:
        return direct.get_model(fit, "integral", 9600)
    folder = extend.ROOT / f"integral_{fit}"
    cfg = read(folder / "plan.json")
    note = read(extend.ROOT / "extend.json")
    assert note["code"] == file_digest(Path(extend.__file__)) and note["updates"] == extend.UPDATES
    assert cfg["source"] == note["parent"] == file_digest(Path(shared.__file__))
    assert cfg["fit"] == fit and cfg["mode"] == "integral" and cfg["tasks"] == shared.TASKS
    assert cfg["cfg"] == shared.CFG and cfg["batch"] == 128 and cfg["steps"] == extend.UPDATES
    assert cfg["snapshots"] == extend.SNAPSHOTS and steps in extend.SNAPSHOTS
    original = read(shared.ROOT / f"integral_{fit}" / "plan.json")
    for k in ["modules", "panels", "params", "tasks", "cfg", "batch", "source", "plan"]:
        assert cfg[k] == original[k], k
    f = folder / f"ema_{steps}.pt"
    cert = read(f.with_suffix(".json"))
    assert cert["sha"] == file_digest(f) and cert["steps"] == steps
    p = torch.load(f, map_location="cpu", weights_only=True)
    assert p["step"] == steps and p["plan"] == cert["plan"] == file_digest(folder / "plan.json")
    net = shared.build("integral")
    net.load_state_dict(p["state"])
    return net.eval().to(memory_format=torch.channels_last), cert


@torch.inference_mode()
def replay(net, initial, goal, prev):
    import cv2

    def encode(img):
        x = cv2.resize(img, (112, 112), interpolation=cv2.INTER_AREA)
        return net.encoder(torch.as_tensor(x).unsqueeze(0))

    target = encode(goal)
    state = encode(initial)
    d = prev.shape[-1]
    prior = torch.as_tensor(np.pad(prev, ((0, 0), (0, 5 - d))))[None]
    return net.commands(state, target, prior)[0, :3, :d].numpy()


class Agent:
    def __init__(self, net, axes, history):
        self.net = net
        self.axes = axes
        self.history = history.copy()
        self.steps = 0
        self.outputs = []
        self.events = []
        self.timings = []
        self.pictures = []

    @torch.inference_mode()
    def issue(self, rgb, goal, live):
        tic = time.monotonic()
        current = rgb[:, -1] if rgb.ndim == 5 else rgb
        n = len(current)
        if self.steps == 0:
            self.initial_hash = digest(rgb)
            self.goal_hash = digest(goal)
            self.goals = (goal[:, -1] if goal.ndim == 5 else goal).copy()
            assert self.goals.shape == current.shape == (n, 224, 224, 3)
            assert self.history.shape == (n, 5, self.axes)
            self.plans = np.zeros((n, 3, self.axes), np.float32)
            assert live.all()
            self.targets = [self.net.encoder(direct.image(img)) for img in self.goals]
            self.window = self.history.copy()
        assert 0 <= self.steps < 50
        if self.steps % 3 == 0:
            for i in np.flatnonzero(live).tolist():
                prev = self.window[i]
                frame = current[i].copy()
                z = self.net.encoder(direct.image(frame))
                cmd = self.net.commands(z, self.targets[i], pad(prev))[0, :3, : self.axes].numpy()
                assert (
                    cmd.shape == (3, self.axes) and np.isfinite(cmd).all() and np.max(abs(cmd)) <= 1
                )
                self.plans[i] = cmd
                self.pictures.append(frame)
                self.events.append(
                    dict(
                        i=i,
                        step=self.steps,
                        prev=prev.tolist(),
                        image=digest(frame),
                        proposal=cmd.tolist(),
                    )
                )
        actions = self.plans[:, self.steps % 3].copy()
        actions[~live] = 0
        self.outputs.append(actions.copy())
        self.window = np.concatenate((self.window[:, 1:], actions[:, None]), axis=1)
        self.steps += 1
        self.timings.append(1000 * (time.monotonic() - tic))
        return actions

    def verify(self, first):
        actions = np.stack(self.outputs)
        checks = []
        for event, img in zip(self.events, self.pictures, strict=True):
            i, t = event["i"], event["step"]
            stop = int(first[i] or 50)
            assert t < stop and digest(img) == event["image"]
            prev = np.concatenate([self.history[i], actions[:t, i]])[-5:]
            assert np.array_equal(prev, np.asarray(event["prev"], np.float32))
            tape = replay(self.net, img, self.goals[i], prev)
            assert np.array_equal(tape, np.asarray(event["proposal"], np.float32))
            until = min(t + 3, stop)
            assert np.array_equal(tape[: until - t], actions[t:until, i])
            assert not np.any(actions[stop:, i])
            checks.append(
                dict(i=i, step=t, replay=digest(tape), issued=digest(actions[t:until, i]))
            )
        assert len(checks) == sum(((v or 50) + 2) // 3 for v in first)
        return checks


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
    assert official
    torch.set_num_threads(1)
    params = preflight(a.clear, a.fit)
    split_path = ROOT / "pfi" / task / "panels.json"
    split = read(split_path)
    label = "released"
    out = OUT / str(a.steps) / str(a.fit) / label / task / f"eval_{a.seed}"
    out.mkdir(exist_ok=True, parents=True)
    f = (out / ".lock").open("a")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index_path = root / "index.json"
    index = read(index_path)
    src = a.clear / "manifests" / "v0.9" / task / f"moderate-seed{a.seed}-n100.json"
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
    runner._seed_everything(a.seed, cpu_threads=1)
    cfg = runner._compose_config(task, a.upstream.resolve())
    with open_dict(cfg):
        cfg.eval.num_eval = 100
        cfg.eval.goal_offset_steps = int(spec.goal_offset)
        cfg.eval.eval_budget = int(spec.eval_budget)
        cfg.world.num_envs = 100
        cfg.world.max_episode_steps = 2 * int(spec.eval_budget)
        cfg.seed = a.seed
    path = a.data / FILE_NAMES[task]
    fp = manifest["dataset"]["fingerprint"]
    check = data.file_sha256 if fp["kind"] == "file-sha256" else data.metadata_fingerprint
    if check(path) != fp["value"]:
        raise ValueError("Dataset changed")
    dataset = swm.data.HDF5Dataset(
        path=path, keys_to_cache=cfg.dataset.keys_to_cache, cache_dir=a.data
    )
    pairs = draw(dataset, a.seed, 100, 25)
    seen = len(set(split["train"]).intersection(x["episode_id"] for x in pairs))
    net, cert = load(a.fit, a.steps)
    assert sum(p.numel() for p in net.parameters()) == params
    with Archive(task, root=a.data) as db:
        axes = int(db.act.shape[-1])
        history, rows = history_for(db, pairs, axes)
    policy = Agent(net, axes, history)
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
        model=cert["sha"],
        plan=cert["plan"],
        fit=a.fit,
        updates=a.steps or 9600,
        params=params,
        episodes=file_digest(split_path),
        source=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                base=base,
                reference=ref,
                stream_world=stream,
                dense_clear=previous,
                context_actions=context,
                integral_eval=direct,
                integral=shared,
                cadence_clear=cadence,
                extend_fit=extend,
            ).items()
        },
        index=file_digest(index_path),
        manifest=file_digest(src),
        dataset=fp,
        clear=repo,
        upstream=lewm,
        packages=packages,
        device="cpu",
        axes=axes,
        budget=50,
        commit=3,
        width=0,
        rounds=0,
        history=5,
        n=len(pairs),
        seen=seen,
        rows=hashlib.sha256(np.asarray([[x["episode_id"], x["start_step"]] for x in pairs]).tobytes()).hexdigest(),
        primary="Shared Integral inverse at the stated update count with observation refresh after three commands. Five raw commands before the current row, left padded with zeros only at the episode boundary, then the latest five actions. No forward-model calls or candidate search at inference. Released LeWM rules: starts drawn as in the released eval.py at the stated seed, the environment's own success test, training episodes not excluded and counted in the seen field. One run per group, reported beside the published four-task numbers. Log timing and losses at both deadlines. Reproduce every decision on CPU.",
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
        total_forecast_steps=0,
        history=history.tolist(),
        history_rows=rows.tolist(),
        action_sha=hashlib.sha256(actions.tobytes()).hexdigest(),
        actions=actions.tolist(),
        events=policy.events,
        peak_gpu=torch.cuda.max_memory_allocated(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        scores=[
            dict(
                episode=x["episode_id"], start=x["start_row"], goal=x["goal_row"], success=bool(win)
            )
            for x, win in zip(pairs, wins, strict=True)
        ],
    )
    save_json(out / "score.json", receipt)
    print(
        "completed",
        task,
        a.fit,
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
    p.add_argument("--fit", type=int, choices=[3072, 3073, 3074], required=True)
    p.set_defaults(kind="extend")
    p.add_argument("--steps", type=int, choices=[0, *extend.SNAPSHOTS], required=True)
    p.add_argument("--seed", type=int, choices=[0, 1, 42], required=True)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--upstream", type=Path, default=Path("scratch/v12_official/le-wm"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    run(p.parse_args())
