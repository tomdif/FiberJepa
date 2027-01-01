"""Compare the nine-source inverse to its four-source ancestor under identical feedback."""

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
from . import omni_v12_way_guide as guide
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_evaluate import panel

Lanes = stream.Lanes
digest = stream.digest


from . import omni_v12_dense_clear as previous

history_for = previous.history_for
preflight = previous.preflight


class Adapter(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.direct = net

    @property
    def encoder(self):
        return self.direct.encoder

    def commands(self, z, g, prev):
        # The public suite uses only the first two or five of eight axes.
        assert prev.shape[1:] == (5, 5)
        return self.direct.commands(z, g, torch.nn.functional.pad(prev, (0, 3)))


def load(fit):
    folder = Path("scratch/v12_guide_public")
    p = folder / f"comparison/way_fit/{fit}/plan.json"
    w = folder / f"way_fit/guide_{fit}.pt"
    spec = read(p)
    cert = read(p.with_name("score.json"))
    assert spec["fit"] == fit and spec["parent"] == file_digest(
        shared.ROOT / f"integral_{fit}" / "ema_9600.pt"
    )
    for k in ["control", "way_guide", "coherence"]:
        assert spec["modules"][k] == file_digest(Path(__file__).with_name("omni_v12_" + k + ".py"))
    assert cert["sha"] == file_digest(w)
    checkpoint = torch.load(w, weights_only=True, map_location="cpu")
    assert cert["plan"] == checkpoint["plan"] == file_digest(p)
    split = ROOT / "comparison/scope_cache/plan.json"
    assert spec["source"] == file_digest(split)
    manifest = read(split)
    for task in shared.TASKS:
        training = set(read(ROOT / "pfi" / task / "panels.json")["train"])
        assert set(manifest["registry"][task]["ids"]) <= training
    assert len(spec["groups"]) == 9 and spec["steps"] == 4800
    net = guide.Guide()
    net.load_state_dict(checkpoint["state"])
    return Adapter(net).eval(), cert, spec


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
    assert preflight(a.clear, a.fit) == 3102801
    split_path = ROOT / "pfi" / task / "panels.json"
    split = read(split_path)
    label = "strict" if official else f"dev{a.smoke}"
    out = ROOT / "comparison" / "guide_clear" / str(a.fit) / label / task / f"eval_{a.seed}"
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
    net, cert, train = load(a.fit)
    params = train["params"]
    assert params == 3941208
    assert sum(p.numel() for p in net.parameters()) == params
    with Archive(task, root=a.data) as db:
        axes = int(db.act.shape[-1])
        history, rows = history_for(db, pairs, axes)
    policy = cadence.Agent(net, axes, history)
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
                dense_clear=previous,
                cadence_clear=cadence,
                way_guide=guide,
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
        commit=3,
        width=0,
        rounds=0,
        history=5,
        n=len(pairs),
        primary="Shared nine-source direct policy. Inherit the interface and replay of the three-command four-source evaluation. Compare model transfer, retained successes, public joint Direct and both deadlines. No explicit transition calls at inference.",
        training=train["source"],
        origin=train["parent"],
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
        total_forecast_steps=0,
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
    p.set_defaults(kind="guide")
    p.add_argument("--seed", type=int, choices=[0, 1, 42], required=True)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--data", type=Path, default=Path("/root/jepa-lab/data"))
    p.add_argument("--upstream", type=Path, default=Path("scratch/v12_official/le-wm"))
    p.add_argument("--clear", type=Path, default=Path("scratch/CLEAR-LeWM"))
    run(p.parse_args())
