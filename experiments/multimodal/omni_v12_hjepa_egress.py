"""Run frozen OmniFiber policies under the public H-JEPA trajectory evaluator.
Only archived/live RGB and issued actions reach any actor. Upstream reset and
success hooks use the additional dataset fields exactly as released.
"""

import argparse
import copy
import hashlib
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read, stamp
from .omni_v12_egress_confirm import FOLDER, policy, sources
from .omni_v12_hjepa_compare import DATA, REV, TASKS, UP, Adapter

OUT = ROOT / "hjepa_v3"


def actor(task, seed):
    assert task == "pusht"
    plan = read(FOLDER / "plan.json")
    assert plan["sources"] == sources() and plan["dims"] == [7, 192, 4]
    act, sha = policy("both", seed)
    assert sha == plan["weights"][str(seed)]
    return act, sha


def locked(task):
    import stable_worldmodel as swm
    from omegaconf import OmegaConf

    assert Path(swm.__file__).resolve().parent == (UP / "stable_worldmodel").resolve()
    assert subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip() == REV
    subprocess.run(["git", "-C", str(UP), "diff", "--quiet", "HEAD", "--", "."], check=True)
    cfg_name, artifact, budget, expected = TASKS[task]
    path = UP / f"h_jepa/config/eval/{cfg_name}.yaml"
    config = OmegaConf.load(path)
    assert config.eval.eval_budget == budget and config.eval.num_eval == 50
    assert file_digest(DATA / artifact) == expected
    assert expected + "  " + artifact in Path("scratch/v12_hj_eval/SHA256SUMS").read_text()
    src = Path(__file__).parent
    meta = dict(
        revision=REV,
        config=file_digest(path),
        world=file_digest(UP / "stable_worldmodel/world.py"),
        data=artifact,
        hash=expected,
        n=50,
        budget=budget,
        offset=config.eval.goal_offset_steps,
        task=task,
        source=file_digest(Path(__file__)),
        fits={str(s): actor(task, s)[1] for s in [3072, 3073, 3074]},
        dependencies={**sources(), "hjepa_compare": file_digest(src / "omni_v12_hjepa_compare.py")},
        held_out_plan=file_digest(FOLDER / "plan.json"),
        input="RGB only and command history. Use the same full-frame approach as on the new internal comparison.",
        arm="both",
    )
    out = OUT / task
    out.mkdir(exist_ok=True, parents=True)
    plan = out / "plan.json"
    if plan.exists():
        assert read(plan)["protocol"] == meta
    else:
        save_json(plan, dict(when=stamp(), protocol=meta))
    return config


def evaluate(task, seed):
    import cv2
    import stable_worldmodel as swm
    from omegaconf import OmegaConf

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cfg = locked(task)
    name, artifact, budget, expected = TASKS[task]
    allow = []
    if task == "ant":
        from sklearn.preprocessing import StandardScaler

        allow = [
            np._core.multiarray._reconstruct,
            np._core.multiarray.scalar,
            np.ndarray,
            np.dtype,
            StandardScaler,
        ] + [type(np.dtype(t)) for t in ["str", "float32", "float64", "int64", "int32", "uint8", "bool"]]
    with torch.serialization.safe_globals(allow):
        payload = torch.load(DATA / artifact, weights_only=True, map_location="cpu")
    assert len(payload["data"]) == 50
    cfg.world.max_episode_steps = 2 * budget
    cfg.world.num_envs = 1
    world_config = OmegaConf.to_container(cfg.world, resolve=True)
    out = OUT / task
    callables = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    print("tasks", task, len(payload["data"]), budget, world_config, flush=True)
    for fit in [seed]:
        dest = out / f"s{fit}"
        dest.mkdir(exist_ok=True, parents=True)
        policy, sha = actor(task, fit)
        np.random.seed(42)
        torch.manual_seed(42)
        random.seed(42)
        world = swm.World(**world_config, image_shape=(int(cfg.eval.img_size),) * 2)
        outcomes = []
        try:
            for i in range(50):
                f = dest / f"task_{i:02d}.json"
                q = {
                    k: v
                    for k, v in payload.items()
                    if k not in ("data", "episodes_idx", "start_steps", "process")
                }
                q["data"] = [copy.deepcopy(payload["data"][i])]
                for k in ["episodes_idx", "start_steps"]:
                    if k in payload:
                        q[k] = payload[k][i : i + 1]
                adapter = Adapter(policy)
                world.set_policy(adapter)
                meta = world.evaluate_from_dataset(
                    None,
                    episodes_idx=None,
                    start_steps=None,
                    goal_offset_steps=int(cfg.eval.goal_offset_steps),
                    eval_budget=budget,
                    callables=callables,
                    load_eval_trajs_path=q,
                    process={},
                    start_state_mode=cfg.eval.get("start_state_mode", "dataset_full"),
                    goal_state_mode=cfg.eval.get("goal_state_mode", "dataset_full"),
                )
                win = bool(meta["episode_successes"][0])
                if task != "ant":
                    pixels = payload["data"][i]["pixels"]
                    ref = hashlib.sha256(
                        pixels[[0, -1]].permute(0, 2, 3, 1).contiguous().numpy().tobytes()
                    ).hexdigest()
                    assert ref == adapter.initial
                assert len(adapter.outputs) == budget
                row = dict(
                    fit=fit,
                    index=i,
                    task=task,
                    win=win,
                    step=int(meta["steps_to_success"][0]) if win else 0,
                    inputs=adapter.initial,
                    ms=adapter.times,
                    actions=np.array(adapter.outputs).tolist(),
                    protocol=file_digest(out / "plan.json"),
                    weight=sha,
                )
                if f.exists():
                    old = read(f)
                    assert old["protocol"] == row["protocol"] and old["weight"] == sha and old["win"] == win
                else:
                    save_json(f, row)
                outcomes.append(win)
                if (i + 1) % 10 == 0 or i == 0:
                    print(task, fit, i + 1, sum(outcomes), flush=True)
        finally:
            world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[3072, 3073, 3074])
    a = p.parse_args()
    if a.seed is None:
        locked("pusht")
    else:
        evaluate("pusht", a.seed)
