"""Cold episode, warm process. Time identical first observations through a new plan.

Uses the pinned H-JEPA evaluation environment to create the actual policy input
for each public task. One completed get_action call, including the first full
search, is the unit. The nine subsequent buffer reads are never timed.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .catalog import require

TASKS = ("cube", "pusht", "ant", "fourroom")
OUT = Path("benchmarks/performance")
WARMUPS = 5
N = 50


def sha256(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def model_bundle(task, family):
    from scripts.reference_h import INFO, OmegaConf, fetch, planning_eval, repo, reviewed

    key = f"{task}_{family}"
    prefix = f"{task}/{key}/seed42/"
    weight = prefix + key + "_object.ckpt"
    file = fetch(weight)
    fetch(prefix + "normalizer.pt")
    kind = "flat" if family == "lewm" else family.split("_")[-1]
    cfg = OmegaConf.load(repo / f"h_jepa/config/eval/{task}_{kind}.yaml")
    cfg.seed = 42
    cfg.eval.num_eval = 1
    cfg.policy = str(file.resolve())
    with torch.serialization.safe_globals(reviewed()):
        model = torch.load(file, map_location="cpu", weights_only=True).cuda()
        count = sum(p.numel() for p in model.parameters())
        proc = planning_eval._build_eval_process_from_policy_normalizer(cfg, model=model)
        transform = {k: planning_eval.img_transform(cfg) for k in ("pixels", "goal")}
        policy = planning_eval._build_policy(cfg, proc, transform, model=model)
    require(policy.flatten_receding_horizon == 10, "Expected ten commands per replan")
    levels = getattr(policy.solver, "level_solvers", {1: policy.solver})
    generators = [
        (s.torch_gen, s.torch_gen.initial_seed())
        for s in levels.values()
        if hasattr(s, "torch_gen")
    ]
    return (
        policy,
        generators,
        dict(
            fit=42,
            device="cuda",
            parameters=count,
            object=INFO["files"][weight],
            normalizer=INFO["files"][prefix + "normalizer.pt"],
            revision=INFO["revision"],
        ),
    )


class Capture:
    """The real evaluator constructs the input, then receives a dummy action."""

    def set_env(self, env):
        self.env = env

    def reset(self):
        self.info = None

    def get_action(self, info, **kwargs):
        require(self.info is None, "Expected exactly the first observation")
        self.info = copy.deepcopy(info)
        return np.zeros(self.env.action_space.shape, np.float32)


def sample(world, raw, ev, index, capture):
    chunk = {
        **raw,
        "episodes_idx": raw["episodes_idx"][index : index + 1],
        "start_steps": raw["start_steps"][index : index + 1],
        "data": [dict(raw["data"][index])],
    }
    world.evaluate_from_dataset(
        None,
        episodes_idx=None,
        start_steps=None,
        goal_offset_steps=ev["goal_offset_steps"],
        eval_budget=1,
        callables=ev["callables"],
        load_eval_trajs_path=chunk,
        start_state_mode=ev.get("start_state_mode", "dataset_full"),
        goal_state_mode=ev.get("goal_state_mode", "dataset_full"),
    )
    require(capture.info is not None, "No policy observation")
    return capture.info


def one(entry, inputs, index, env):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from scripts.reference_h import planning_eval

    policy, generators, meta = entry
    for gen, seed in generators:
        gen.manual_seed(seed + index)
    policy.set_env(env)
    policy.reset()
    obs = copy.deepcopy(inputs)
    # Set names and create any Python buffers before entering the timed region.
    with (
        contextlib.redirect_stdout(io.StringIO()),
        torch.enable_grad(),
        sdpa_kernel(SDPBackend.MATH),
    ):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        a = policy.get_action(obs)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1e6
    require(a.shape == env.action_space.shape and np.isfinite(a).all(), "Bad first action")
    if meta["fit"] == 42:
        solves = planning_eval.pop_solve_records(policy.solver)
        require(len(solves) > 0 and len(policy._action_buffer) == 9, "No fresh search")
        calls = len(solves)
    else:
        require(policy.i == 1 and policy.acts.shape[1] >= 10, "Missing planned commands")
        calls = None
    return dict(ms=elapsed, action=sha256(a), solves=calls)


def run(task, n, dest):
    import cv2

    from experiments.stride.phase import Schedule
    from fiber.hbench import load_raw
    from scripts.native_h import Adapter
    from scripts.reference_h import BEST, planning_eval, repo
    from scripts.run_hjepa import build_policy

    require(n == N or dest != OUT, "Smoke tests belong outside the published data")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    swm = planning_eval.swm
    require(
        (repo / "stable_worldmodel").resolve() == Path(swm.__file__).resolve().parent, "World fork"
    )
    raw = load_raw(task)
    cfg = yaml.safe_load((repo / f"h_jepa/config/eval/{task}_flat.yaml").read_text())
    ev = cfg["eval"]
    kw = {**cfg["world"], "num_envs": 1, "max_episode_steps": 2 * ev["eval_budget"]}
    world = swm.World(**kw, image_shape=(ev["img_size"],) * 2)
    try:
        capture = Capture()
        world.set_policy(capture)
        device = "cpu" if task in ("ant", "fourroom") else "cuda"
        controller = build_policy(task, 0, device)
        meta = dict(
            fit=0,
            device=device,
            parameters=controller.meta["parameters"],
            object=controller.meta["ckpt"],
        )
        methods = {"fiber": (Adapter(controller, task, world), [], meta)}
        if task == "cube":
            retimed = Schedule(build_policy(task, 0, device), "clasp5")
            methods["clasp5"] = (Adapter(retimed, task, world), [], meta)
        for family in [BEST[task], "lewm"]:
            methods[family] = model_bundle(task, family)
        order = list(methods)
        result = dict(
            task=task,
            batch=1,
            warmup=WARMUPS,
            n=n,
            seed=0,
            commit=10,
            unit="first action after planning",
            parameters={name: v[2] for name, v in methods.items()},
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            precision=torch.get_float32_matmul_precision(),
            cuda=torch.version.cuda,
            threads=torch.get_num_threads(),
            opencv=cv2.getNumThreads(),
            python=platform.python_version(),
            records=[],
        )
        for k in range(-WARMUPS, n):
            index = k % N
            info = sample(world, raw, ev, index, capture)
            turn = k % len(order)
            sequence = order[turn:] + order[:turn]
            calls = {name: one(methods[name], info, index, world.envs) for name in sequence}
            if k >= 0:
                result["records"].append(
                    dict(
                        index=index,
                        episode=int(raw["episodes_idx"][index]),
                        step=int(raw["start_steps"][index]),
                        pixels=sha256(info["pixels"]),
                        goal=sha256(info["goal"]),
                        calls=calls,
                    )
                )
                print("Timed", task, k + 1, n, flush=True)
        dest.mkdir(exist_ok=True, parents=True)
        with (dest / f"first-{task}.json").open("x") as fp:
            fp.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    finally:
        for env in world.envs.unwrapped.envs:
            u = env.unwrapped
            if getattr(u, "_renderer", None) is not None:
                u._renderer.close()
                u._renderer = None
        world.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=TASKS)
    cli.add_argument("--n", type=int, default=N)
    cli.add_argument("--dest", type=Path, default=OUT)
    run(**vars(cli.parse_args()))
