"""Planning from Imitation evaluation with native SWM 0.1.1 success rules.
Run the 50 independent environments serially. Sample the whole noise batch
before slicing to reproduce the upstream RNG order. Preserve raw decisions.
"""

import argparse
import importlib.metadata
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from . import omni_v12_pfi_plans as models
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_eval import Adapter, noise, pair_extract
from .omni_v12_pfi_split import BASE, FILES, OUT, SEEDS, UP, register, times


def select(task, method, fit):
    if task == "pusht" and method in ["terminal", "switch"]:
        from .omni_v12_pfi_finish import load
    elif task == "reacher" and method in ["short", "fixed", "sweep"]:
        from .omni_v12_pfi_elbow import load
    else:
        raise ValueError((task, method))
    return load(fit, method)


def run(task, fit, method, settings, lo, hi):
    import stable_worldmodel as swm
    import stable_worldmodel.world.world as module

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(511)
    pkg = Path(swm.__file__).parent
    assert pkg.resolve() == Path("scratch/v12_ham_pkg/stable_worldmodel").resolve()
    assert importlib.metadata.version("stable-worldmodel") == "0.1.1"
    root = OUT / task
    data, _ = register(task)
    cfg = OmegaConf.load(UP / f"pfi/configs/eval/{task}.yaml")
    assert cfg.eval.dataset_name == FILES[task] and int(cfg.eval.num_eval) == 50
    db = swm.data.HDF5Dataset(
        path=BASE / (FILES[task] + ".h5"), keys_to_cache=list(cfg.dataset.keys_to_cache)
    )
    agent, w = select(task, method, fit)
    commit = 25
    folder = root / f"eval/{method}_{fit}"
    folder.mkdir(exist_ok=True, parents=True)
    spec = dict(
        panels=file_digest(root / "panels.json"),
        task=task,
        fit=fit,
        method=method,
        commit=commit,
        weights=w,
        source=file_digest(Path(__file__)),
        agent=file_digest(Path(models.__file__)),
        runner=file_digest(Path(__file__).with_name("omni_v12_pfi_eval.py")),
        code={
            k: file_digest(Path(__file__).with_name(f"omni_v12_{k}.py"))
            for k in [
                "hjepa_compare",
                "ham_eval",
                "pfi_filtered",
                "pfi_direct",
                "egress",
                "shoot",
                "evaluate",
                "control",
                "coherence",
            ]
        },
        world=file_digest(Path(module.__file__)),
        versions={
            k: importlib.metadata.version(k)
            for k in ["torch", "numpy", "stable-worldmodel", "gymnasium", "mujoco", "pymunk"]
        },
        convention="Native SWM evaluation, 50 serial starts per seed. Full 50-action noise batches before slicing. Raw initial pair, first policy pair and complete actions. Count prefix terminations.",
    )
    lock = folder / "plan.json"
    if lock.exists():
        assert read(lock) == spec
    else:
        save_json(lock, spec)
    digest = file_digest(lock)
    for kind in settings:
        h, budget, n = times(task, kind)
        cfg.world.num_envs = 1
        cfg.world.max_episode_steps = 2 * budget
        call = OmegaConf.to_container(cfg.eval.callables, resolve=True)
        env = swm.World(**cfg.world, image_shape=(224, 224))
        try:
            space = env.envs.action_space
            assert np.all(space.low == -1) and np.all(space.high == 1)
            dim = space.shape[-1]
            for seed in range(lo, hi + 1):
                dest = folder / f"{kind}_{seed:02}"
                dest.mkdir(exist_ok=True)
                table = data["panels"][f"{h}_{seed}"]
                starts = table["starts"]
                eps = table["episodes"]
                draws = noise(seed, n, dim)
                ok = []
                pre = []
                times_ms = []
                tic = time.monotonic()
                for i in range(50):
                    j = table["permutation"][i] if kind == "cross" else i
                    f = dest / f"case_{i:02}.json"
                    task_id = [seed, i, int(eps[i]), int(starts[i]), j, int(eps[j]), int(starts[j]) + h]
                    if f.exists():
                        r = read(f)
                        assert r["plan"] == digest and r["query"] == task_id
                    else:
                        actor = Adapter(agent, draws[:, i], commit)
                        env.set_policy(actor)
                        expected = []
                        extractor = pair_extract(module._extract_init_goal, eps[j], starts[j], expected)
                        with patch.object(module, "_extract_init_goal", extractor):
                            metric = env.evaluate(
                                dataset=db,
                                episodes_idx=[eps[i]],
                                start_steps=[starts[i]],
                                goal_offset=h,
                                eval_budget=budget,
                                callables=call,
                            )
                        steps = len(actor.history)
                        succeeded = bool(metric["episode_successes"][0])
                        assert 0 < steps <= budget and (succeeded or steps == budget)
                        assert expected == [actor.initial]
                        assert np.array_equal(np.array(actor.history)[:n], draws[: min(steps, n), i])
                        r = dict(
                            plan=digest,
                            setting=kind,
                            query=task_id,
                            budget=budget,
                            noise=n,
                            initial=actor.initial,
                            first=actor.first,
                            steps=steps,
                            success=succeeded,
                            prefix_success=succeeded and steps <= n,
                            actions=np.stack(actor.history).tolist(),
                            ms=actor.ms,
                        )
                        save_json(f, r)
                    ok.append(r["success"])
                    pre.append(r["prefix_success"])
                    times_ms.extend(r["ms"])
                    if i in [0, 9, 24, 49]:
                        print(
                            stamp(),
                            task,
                            method,
                            fit,
                            kind,
                            seed,
                            "trials",
                            i + 1,
                            "wins",
                            sum(ok),
                            "prefix",
                            sum(pre),
                            "wall",
                            round(time.monotonic() - tic, 2),
                            flush=True,
                        )
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=FILES, required=True)
    p.add_argument("--fit", choices=SEEDS, type=int, required=True)
    p.add_argument("--method", choices=["terminal", "switch", "short", "fixed", "sweep"], required=True)
    p.add_argument("--settings", nargs="+", default=["off", "p3", "p10", "cross", "far"])
    p.add_argument("--lo", type=int, default=1)
    p.add_argument("--hi", type=int, default=10)
    run(**vars(p.parse_args()))
