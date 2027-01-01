"""Short Hops task selection, SWM version and horizon. Independent closed-loop policy."""

import argparse
import hashlib
import importlib.metadata
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_egress import ExitPolicy
from .omni_v12_ham_fit import H5, NEW, SEEDS, UP, split
from .omni_v12_hjepa_compare import Adapter
from .omni_v12_impulse import Impulse
from .omni_v12_orbit import Body
from .omni_v12_orbit_eval import Agent
from .omni_v12_polar import Harmonics


class CleanAgent(Agent):
    def __init__(self, model):
        self.encoder = Harmonics(read(NEW / "motor_color.json"))
        self.kind = "best_self"
        self.model = model.eval()
        self.commit = 3


class CleanPlan(ExitPolicy):
    def __init__(self, model, impulse):
        self.actor = CleanAgent(model)
        self.impulse = impulse.eval()
        self.h = 7
        self.width = 192
        self.rounds = 4
        self.method = "both"


def checkpoint(s):
    inv = NEW / f"full_s{s}"
    dyn = NEW / f"impulse_v1/fit_{s}"
    a = read(inv / "done.json")
    b = read(dyn / "receipt.json")
    cfg = read(NEW / "moments.json")
    assert cfg["spec"]["split"] == file_digest(NEW / "clean.json")
    assert cfg["spec"]["motor"] == file_digest(NEW / "motor_color.json")
    assert read(NEW / "motor_color.json")["split"] == cfg["spec"]["split"]
    assert a["sha"] == file_digest(inv / "weights.pt") and b["model"] == file_digest(dyn / "model.pt")
    assert read(inv / "config.json")["inputs"] == read(dyn / "spec.json")["initial"] == cfg["sha256"]
    m = Body()
    m.load_state_dict(torch.load(inv / "weights.pt", weights_only=True, map_location="cpu")["state"])
    f = Impulse()
    f.load_state_dict(torch.load(dyn / "model.pt", weights_only=True, map_location="cpu")["state"])
    return CleanPlan(m, f), dict(head=a["sha"], response=b["model"], cache=cfg["sha256"])


def run(s, h):
    import cv2
    import stable_worldmodel as swm

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert importlib.metadata.version("stable-worldmodel") == "0.1.1"
    pkg = Path(swm.__file__).parent
    assert pkg.resolve() == Path("scratch/v12_ham_pkg/stable_worldmodel").resolve()
    cfg = OmegaConf.load(UP / "config/eval/pusht.yaml")
    clean = read(NEW / "clean.json")
    assert clean == split()[0] and cfg.seed == 42
    assert cfg.world.env_name == "swm/PushT-v1" and cfg.eval.dataset_name == H5.stem
    path = NEW / f"eval_{h}/s{s}"
    path.mkdir(exist_ok=True, parents=True)
    actor, weights = checkpoint(s)
    meta = dict(
        fit=s,
        offset=h,
        budget=2 * h,
        weights=weights,
        split=file_digest(NEW / "clean.json"),
        source=file_digest(Path(__file__)),
        adapter=file_digest(Path(__file__).with_name("omni_v12_hjepa_compare.py")),
        world=file_digest(pkg / "world/world.py"),
        suite="stable-worldmodel==0.1.1",
        protocol="Official evaluation with one environment at a time. Seed 42 sampler from eval.py. 200 rows per offset. Replan each 3 actions.",
    )
    lock = path / "plan.json"
    if lock.exists():
        assert read(lock) == meta
    else:
        save_json(lock, meta)
    call = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    db = swm.data.HDF5Dataset(path=H5, keys_to_cache=list(cfg.dataset.keys_to_cache))
    world = swm.World(
        env_name=cfg.world.env_name, num_envs=1, max_episode_steps=4 * h, image_shape=(224, 224)
    )
    summary = []
    try:
        for i, t in enumerate(clean["panels"][str(h)]):
            f = path / f"trial_{i:03}.json"
            if f.exists():
                result = read(f)
                assert result["task"] == t and result["plan"] == file_digest(lock)
            else:
                agent = Adapter(actor)
                world.set_policy(agent)
                metric = world.evaluate(
                    dataset=db,
                    start_steps=[t["start"]],
                    goal_offset=h,
                    eval_budget=2 * h,
                    episodes_idx=[t["episode"]],
                    callables=call,
                )
                row = db.get_row_data([t["row"], t["row"] + h])
                frame = row["pixels"]
                if torch.is_tensor(frame):
                    frame = frame.numpy()
                if frame.shape == (2, 3, 224, 224):
                    frame = frame.transpose(0, 2, 3, 1)
                assert frame.shape == (2, 224, 224, 3)
                assert hashlib.sha256(frame.tobytes()).hexdigest() == agent.initial
                win = bool(metric["episode_successes"][0])
                actions = np.array(agent.outputs)
                assert 0 < len(actions) <= 2 * h and (win or len(actions) == 2 * h)
                result = dict(
                    task=t,
                    plan=file_digest(lock),
                    inputs=agent.initial,
                    win=win,
                    steps=len(actions),
                    ms=agent.times,
                    actions=actions.tolist(),
                )
                save_json(f, result)
            summary.append(result["win"])
            if i == 0 or (i + 1) % 25 == 0:
                print(stamp(), s, h, len(summary), sum(summary), flush=True)
    finally:
        world.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--offset", type=int, choices=[25, 50, 75], required=True)
    a = p.parse_args()
    run(a.seed, a.offset)
