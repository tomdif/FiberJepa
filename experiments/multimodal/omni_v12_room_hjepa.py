"""Run frozen OmniFiber policies under the public H-JEPA trajectory evaluator.
Only archived/live RGB and issued actions reach any actor. Upstream reset and
success hooks use the additional dataset fields exactly as released.
"""

import argparse
import copy
import hashlib
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read, stamp

UP = Path("scratch/v12_hjepa_upstream")
DATA = Path("/root/jepa-lab/data/hjepa")
REV = "3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7"
TASKS = {
    "room": (
        "fourroom_l3",
        "fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt",
        210,
        "c2942918f7f6484de3b58f26023a8a49349da8d4bc82bb293e7347699c5f52ba",
    ),
}
OUT = ROOT / "hjepa_v1"


def actor(task, seed):
    from .omni_v12_actuated_room import CACHE, Actuated

    path = CACHE / f"{seed}.json"
    model = read(path)
    assert model["source"] == file_digest(Path(__file__).with_name("omni_v12_actuated_room.py"))
    return Actuated(model), file_digest(path)


def image(infos, k):
    x = np.asarray(infos[k])
    if x.ndim == 5:
        x = x[:, -1]
    assert x.dtype == np.uint8 and x.ndim == 4 and x.shape[-1] == 3 and len(x) == 1
    return x[0].copy()


class Adapter:
    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def set_env(self, env):
        pass

    def reset(self):
        self.pending = []
        self.initial = None
        self.times = []
        self.outputs = []

    def get_action(self, infos):
        if not self.pending:
            tic = time.perf_counter()
            x = image(infos, "pixels")
            if self.initial is None:
                goal = image(infos, "goal")
                self.initial = hashlib.sha256(x.tobytes() + goal.tobytes()).hexdigest()
                self.policy.reset(goal)
            self.pending = list(self.policy.decide(x))
            self.times.append((time.perf_counter() - tic) * 1000)
        u = self.pending.pop(0)
        if not np.isfinite(u).all() or np.max(np.abs(u)) > 1.00001:
            raise ValueError("Invalid action")
        self.outputs.append(u.copy())
        return u[None]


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
        dependencies={"actuated_room": file_digest(src / "omni_v12_actuated_room.py")},
        input="Live and goal RGB only. Analytic non-neural baseline. Fitted action sensitivity and color channel.",
        arm="actuated room",
    )
    out = OUT / task
    out.mkdir(exist_ok=True, parents=True)
    plan = out / "plan.json"
    if plan.exists():
        assert read(plan)["protocol"] == meta
    else:
        save_json(plan, dict(when=stamp(), protocol=meta))
    return config


def evaluate(task):
    import cv2
    import stable_worldmodel as swm
    from omegaconf import OmegaConf

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cfg = locked(task)
    name, artifact, budget, expected = TASKS[task]
    allow = []
    if task == "room":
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
    for fit in (3072, 3073, 3074):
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
    p.add_argument("--task", required=True, choices=list(TASKS))
    evaluate(p.parse_args().task)
