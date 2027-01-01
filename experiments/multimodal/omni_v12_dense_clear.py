"""Evaluate a fixed shared inverse and JEPA with two 25-command decisions.

Supply only the five previous raw commands before the initial observation.
At replanning use only our own five most recent actions. The actor is the
unchanged integral roll policy used for PFI. Replay every decision on CPU.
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


def preflight(clear, fit):
    plan = read(shared.ROOT / f"integral_{fit}" / "plan.json")
    for module, sha in plan["modules"].items():
        assert file_digest(Path(__file__).with_name(f"omni_v12_{module}.py")) == sha
    for task in shared.TASKS:
        panel_path = ROOT / "pfi" / task / "panels.json"
        panel_data = read(panel_path)
        meta = ROOT / task / "index.json"
        assert file_digest(panel_path) == plan["panels"][task] and panel_data["base"] == file_digest(meta)
        episodes = set(panel_data["train"])
        assert len(episodes) == len(panel_data["train"]) and episodes.issubset(read(meta)["splits"]["train"])
        manifests = read(meta)["manifest_digests"]
        assert len(manifests) == 6
        for file, sha in manifests.items():
            src = clear / "manifests" / "v0.9" / task / file
            assert file_digest(src) == sha
            specs = read(src)["pairs"]
            assert len(specs) == 100 and episodes.isdisjoint(x["episode_id"] for x in specs)
        assert episodes.isdisjoint(read(ROOT / "fresh" / (task + ".json"))["episode"])
    return plan["params"]


def history_for(db, pairs, axes):
    raw = db._f["action"]
    assert tuple(raw.shape[1:]) == (axes,) and 0 < axes <= 5
    rows = context.indices([x["start_row"] for x in pairs], [x["start_step"] for x in pairs])
    history = np.zeros((len(rows), 5, axes), np.float32)
    for i, (positions, x) in enumerate(zip(rows, pairs, strict=True)):
        first = int(db._f["ep_offset"][x["episode_id"]])
        stop = x["start_row"]
        assert first + x["start_step"] == stop
        start = max(stop - 5, first)
        assert positions.tolist() == [-1] * (5 - (stop - start)) + list(range(start, stop))
        history[i, 5 - (stop - start) :] = raw[start:stop]
        for j, k in enumerate(positions):
            assert np.array_equal(history[i, j], np.asarray(raw[k], np.float32) if k >= 0 else np.zeros(axes))
    assert np.isfinite(history).all()
    return history, rows


def pad(prev):
    assert len(prev) == 5 and 0 < prev.shape[1] <= 5
    result = torch.zeros(1, 5, 5)
    result[0, :, : prev.shape[1]] = torch.from_numpy(prev)
    return result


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
    tape = []
    for block in range(5):
        act = net.commands(state, target, prior)
        masked = torch.zeros_like(act)
        masked[:, :, :d] = act[:, :, :d]
        tape.append(masked[0, :, :d].numpy())
        state = net.next_state(state, masked, prior)
        prior = masked
    return np.concatenate(tape)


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
            self.plans = np.zeros((n, 25, self.axes), np.float32)
            self.policies = [direct.Universal(self.net, self.axes, "roll") for _ in range(n)]
            assert live.all()
            for i, actor in enumerate(self.policies):
                actor.reset(self.goals[i])
                actor.prev = pad(self.history[i])
        assert 0 <= self.steps < 50
        if self.steps % 25 == 0:
            for i in np.flatnonzero(live).tolist():
                prev = self.history[i] if not self.steps else np.stack(self.outputs[-5:])[:, i]
                actor = self.policies[i]
                assert torch.equal(actor.prev, pad(prev))
                frame = current[i].copy()
                cmd = actor.decide(frame)
                assert cmd.shape == (25, self.axes) and np.isfinite(cmd).all() and np.max(abs(cmd)) <= 1
                self.plans[i] = cmd
                self.pictures.append(frame)
                self.events.append(
                    dict(i=i, step=self.steps, prev=prev.tolist(), image=digest(frame), proposal=cmd.tolist())
                )
        actions = self.plans[:, self.steps % 25].copy()
        actions[~live] = 0
        self.outputs.append(actions.copy())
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
            prev = actions[t - 5 : t, i] if t else self.history[i]
            assert np.array_equal(prev, np.asarray(event["prev"], np.float32))
            tape = replay(self.net, img, self.goals[i], prev)
            assert np.array_equal(tape, np.asarray(event["proposal"], np.float32))
            until = min(t + 25, stop)
            assert np.array_equal(tape[: until - t], actions[t:until, i])
            assert not np.any(actions[stop:, i])
            checks.append(dict(i=i, step=t, replay=digest(tape), issued=digest(actions[t:until, i])))
        assert len(checks) == len(first) + int(np.sum((first == 0) | (first > 25)))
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
    torch.set_num_threads(1)
    params = preflight(a.clear, a.fit)
    split_path = ROOT / "pfi" / task / "panels.json"
    split = read(split_path)
    label = "strict" if official else f"dev{a.smoke}"
    out = ROOT / "comparison" / "dense_clear" / str(a.fit) / label / task / f"eval_{a.seed}"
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
    train = split["train"]
    assert not set(train).intersection(x["episode_id"] for x in pairs)
    assert len(pairs) == (100 if official else a.smoke)
    net, cert = direct.get_model(a.fit, "integral", 9600)
    assert sum(p.numel() for p in net.parameters()) == params
    with Archive(task, root=a.data) as db:
        axes = int(db.act.shape[-1])
        history, rows = history_for(db, pairs, axes)
    policy = Agent(net, axes, history)
    runner._seed_everything(a.seed, cpu_threads=1)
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
        model=cert["sha"],
        plan=cert["plan"],
        fit=a.fit,
        params=params,
        episodes=file_digest(split_path),
        source=file_digest(Path(__file__)),
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in dict(
                base=base,
                reference=ref,
                stream_world=stream,
                context_actions=context,
                integral_eval=direct,
                integral=shared,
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
        commit=25,
        width=0,
        rounds=0,
        history=5,
        n=len(pairs),
        primary="Frozen joint Integral 9600 roll. Five end-exclusive primitive actions left padded with raw zeros. Five action blocks per decision, 25 commands per replan, two decisions at most. No candidate search. Replay every decision on CPU.",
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
        total_forecast_steps=5 * len(policy.events),
        history=history.tolist(),
        history_rows=rows.tolist(),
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
    p.set_defaults(kind="integral")
    p.add_argument("--seed", type=int, choices=[0, 1, 42], required=True)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--upstream", type=Path, default=Path("scratch/v12_official/le-wm"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    run(p.parse_args())
