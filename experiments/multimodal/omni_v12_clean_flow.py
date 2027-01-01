"""Shared command recovery on the world trained with all CLEAR episodes excluded.

Compare the same fixed controller architecture on four environments using
the original upstream batched protocol. The only interface information
taken from the environment is actuator count. All scores come from World.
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
from . import omni_v12_tempo as tempo
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_evaluate import panel

WEIGHT = "0bfdcf569d89c9db2d4867c0314bf6554804f00cf95dce9cd3c61b49465dcf96"
CHECKPOINT = Path("models/multimodal/fiber_v10_clear_excluded_s0.pt")
SPLIT = CHECKPOINT.with_suffix(".train_split.json")
KINDS = ["direct", "split", "shuffled", "nominal"]


def recover(net, current, goal, velocity, mask, last, plan, kind):
    bank = torch.stack([tempo.propose(p, u, m) for p, u, m in zip(plan, last, mask, strict=True)])
    n = len(bank)
    copies = bank.shape[1] * bank.shape[2]

    def expand(x):
        return x[:, None].expand(-1, copies, *x.shape[1:]).flatten(0, 1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=current.is_cuda):
        _, a, b = net.world.rollout_twin(expand(current), expand(velocity), bank.flatten(0, 2), expand(mask))
    shape = (*bank.shape[:4], *current.shape[1:])
    a = a.float().reshape(shape)
    b = b.float().reshape(shape)
    pick, _, _ = torch.vmap(lambda x, y, z, g: tempo.select((x, y), z, g, kind))(a, b, current, goal)
    return bank[torch.arange(n, device=current.device), 0, pick, 0], pick


class Agent:
    def __init__(self, net, ssl, axes, kind):
        self.net = net
        self.ssl = ssl
        self.axes = axes
        self.kind = kind
        self.outputs = []
        self.timings = []
        self.events = []
        self.steps = 0

    def set_env(self, env):
        pass

    def encode(self, rgb):
        t = torch.from_numpy(np.ascontiguousarray(rgb))
        if t.ndim == 5:
            t = t[:, -1]
        return torch.cat(
            [self.net.vision_disreg.encode_patches(self.ssl.encode_rgb_world(x)[1]) for x in t.split(16)]
        )

    def issue(self, rgb):
        z = self.encode(rgb)
        if self.steps == 0:
            self.last = z.new_zeros(len(z), 4, 8)
            self.prev = z
        vel = z - self.prev
        mask = z.new_zeros(len(z), 8)
        mask[:, : self.axes] = 1.0
        # Fixed nominal 24-command horizon truncated with remaining budget.
        h = max(2, min(6, (50 - self.steps + 3) // 4))
        ctx = self.net.flow.encode_context(z, self.goal, vel, mask, z.new_full((len(z),), h / 8), self.last)
        flow = self.net.flow.sample(ctx, mask, k=2, steps=8)[:, 0].float()
        act = flow[:, 0]
        if self.kind != "direct" and self.steps >= tempo.PREFIX:
            parts = [
                recover(self.net, *v, self.kind)
                for v in zip(*(x.split(4) for x in [z, self.goal, vel, mask, self.last, flow]), strict=True)
            ]
            act = torch.cat([u for u, p in parts])
            self.events.append(torch.cat([p for u, p in parts]).tolist())
        self.prev = z
        self.last = act
        return act[:, :, : self.axes].contiguous().cpu().numpy()

    @torch.inference_mode()
    def get_action(self, infos):
        if self.steps % 4 == 0:
            tic = time.monotonic()
            if self.steps == 0:

                def digest(x):
                    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

                self.initial_hash = digest(infos["pixels"])
                self.goal_hash = digest(infos["goal"])
                self.goal = self.encode(infos["goal"])
            self.pending = self.issue(infos["pixels"])
            self.timings.append((time.monotonic() - tic) * 1000)
        u = self.pending[:, self.steps % 4].copy()
        self.steps += 1
        assert np.isfinite(u).all() and abs(u).max() <= 1.0
        self.outputs.append(u.copy())
        return u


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
    out = ROOT / "clean_flow" / label / a.kind / task / f"eval_{a.seed}"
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
    policy = Agent(net, ssl, axes, a.kind)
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
            k: file_digest(Path(v.__file__)) for k, v in dict(base=base, reference=ref, tempo=tempo).items()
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
        commit=4,
        prefix=tempo.PREFIX,
        n=len(pairs),
        primary="split vs direct using frozen v10 flow from the same checkpoint across all four environments. Audit initial RGB hashes, the prefix, individual outcomes, device and timings.",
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
