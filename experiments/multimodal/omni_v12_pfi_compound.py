"""Fresh compound shift for two manipulation tasks.

Freeze the goal derangement, actions, simulator and independent search seeds.
The monitor is downstream of the actor and has no path back into the policy.
Every arm has the same budget and 25-primitive action interval.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from . import omni_v12_pfi_carry as carry
from . import omni_v12_pfi_chart_only as chart_only
from . import omni_v12_pfi_finish as push
from . import omni_v12_pfi_plans as baseline
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_eval import Adapter, noise, pair_extract
from .omni_v12_pfi_repeat import state
from .omni_v12_pfi_split import BASE, FILES, OUT, SEEDS, UP, derange, register, times

ARMS = {"cube": ["carry", "chart", "open"], "pusht": ["switch", "terminal", "ballistic"]}
FOLDER = OUT.parent / "compound"


def manifest(task):
    data, _ = register(task)
    index = read(OUT.parent / task / "index.json")
    allowed = index["splits"]["reserve"]
    if task == "pusht":
        allowed = allowed[4020:]
    assert not set(allowed) & set(data["train"])
    rem = sorted(set(allowed) - set(data["excluded"]))
    h, budget, _ = times(task, "cross")
    rng = np.random.default_rng(981631)
    with h5py.File(BASE / (FILES[task] + ".h5")) as f:
        k = "episode_idx" if "episode_idx" in f else "ep_idx"
        episodes = np.asarray(f[k]).reshape(-1)
        start = np.asarray(f["step_idx"]).reshape(-1)
        labels, lengths = np.unique(episodes, return_counts=True)
        assert np.array_equal(labels, np.arange(len(labels)))
        assert np.all(start[np.where(start == 0)[0]] == 0) and len(np.where(start == 0)[0]) == len(labels)
    rem = [r for r in rem if lengths[r] > h]
    ids = rng.choice(rem, size=100, replace=False)
    starts = rng.integers(0, lengths[ids] - h)
    rows = []
    for block in range(2):
        seq = 46219 + block
        perm = derange(seq)
        for i in range(50):
            a = block * 50 + i
            b = block * 50 + int(perm[i])
            rows.append(
                dict(
                    episode=int(ids[a]),
                    target=int(ids[b]),
                    t=int(starts[a]),
                    u=int(starts[b]),
                    reset=162171 + a,
                    noise=seq,
                    col=i,
                    search=918711 + a,
                )
            )
    spec = dict(
        task=task,
        source=file_digest(Path(__file__)),
        inputs=file_digest(OUT / task / "panels.json"),
        rows=rows,
        arms=ARMS[task],
        seeds=list(SEEDS),
        h=h,
        commit=25,
        prefix=10,
        budget=budget + 10,
        primary="Fixed-seed native resets on unused reserve starts with both 10-command disturbance and crossed goals. Per-fit success and paired difference. Cube carry vs chart with no JEPA loss. PushT switch vs terminal at the same search width. Ballistic removes learned contact corrections.",
    )
    dest = FOLDER / task
    dest.mkdir(exist_ok=True, parents=True)
    f = dest / "plan.json"
    if f.exists():
        assert read(f) == spec
    else:
        save_json(f, spec)
    return spec


def make(task, arm, fit):
    if task == "pusht":
        m, meta = push.load(fit, "terminal" if arm == "terminal" else "switch")
        if arm == "ballistic":
            with torch.no_grad():
                m.impulse.net[-1].weight.zero_()
                m.impulse.net[-1].bias.zero_()
        return m, meta
    if arm == "open":
        return baseline.load(task, arm, fit)
    if arm == "carry":
        return carry.select(task, arm, fit)
    assert arm == "chart"
    base = OUT / "cube" / f"chart_only_{fit}"
    done = read(base / "done.json")
    assert done["sha"] == file_digest(base / "model.pt") and done["plan"] == file_digest(base / "run.json")
    s = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    assert s["meta"]["source"] == file_digest(Path(chart_only.__file__)) and s["meta"]["seed"] == fit
    model = chart_only.Tether(s["cfg"])
    model.load_state_dict(s["state"])
    return carry.Carry(
        model.eval().to(memory_format=torch.channels_last), s["meta"]["physics"], "carry"
    ), dict(**done, policy=file_digest(Path(carry.__file__)))


def frozen(fn, r):
    def extract(*args):
        x, g, v = fn(*args)
        assert "seed" not in x
        x["seed"] = np.array([r["reset"]], dtype=np.int64)
        return x, g, v

    return extract


class Logged(Adapter):
    def set_env(self, env):
        self.monitor = env.envs[0].unwrapped

    def get_action(self, info):
        if len(self.history) in [0, 10]:
            self.trace.append(state(self.monitor, self.task).tolist())
        return super().get_action(info)


def run(task, arm, fit):
    import stable_worldmodel as swm
    import stable_worldmodel.world.world as module

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(511)
    assert Path(swm.__file__).parent.resolve() == Path("scratch/v12_ham_pkg/stable_worldmodel").resolve()
    spec = manifest(task)
    if arm == "lock":
        return
    assert arm in spec["arms"]
    agent, meta = make(task, arm, fit)
    dest = FOLDER / task / f"{arm}_{fit}"
    dest.mkdir(exist_ok=True)
    receipt = dict(
        weights=meta,
        fit=fit,
        arm=arm,
        protocol=file_digest(dest.parent / "plan.json"),
        world=file_digest(Path(module.__file__)),
        deps={
            k: file_digest(Path(__file__).with_name(f"omni_v12_{k}.py"))
            for k in [
                "pfi_eval",
                "pfi_repeat",
                "pfi_plans",
                "pfi_carry",
                "pfi_finish",
                "pfi_chart_only",
                "pfi_tether",
                "impulse",
            ]
        },
    )
    lock = dest / "run.json"
    if lock.exists():
        assert read(lock) == receipt
    else:
        save_json(lock, receipt)
    cfg = OmegaConf.load(UP / f"pfi/configs/eval/{task}.yaml")
    db = swm.data.HDF5Dataset(
        path=BASE / (FILES[task] + ".h5"), keys_to_cache=list(cfg.dataset.keys_to_cache)
    )
    cfg.world.num_envs = 1
    cfg.world.max_episode_steps = 2 * spec["budget"]
    call = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    w = swm.World(**cfg.world, image_shape=(224, 224))
    ok = []
    try:
        dim = w.envs.action_space.shape[-1]
        for j, r in enumerate(spec["rows"]):
            dest_file = dest / f"row_{j:03}.json"
            if dest_file.exists():
                d = read(dest_file)
                assert d["run"] == file_digest(lock) and d["row"] == j
            else:
                commands = noise(r["noise"], 10, dim)[:, r["col"]]
                if task == "pusht":
                    agent.rng.manual_seed(r["search"])
                logged = Logged(agent, commands, 25)
                logged.task = task
                logged.trace = []
                w.set_policy(logged)
                check = []
                extract = pair_extract(module._extract_init_goal, r["target"], r["u"], check)
                with patch.object(module, "_extract_init_goal", frozen(extract, r)):
                    result = w.evaluate(
                        dataset=db,
                        episodes_idx=[r["episode"]],
                        start_steps=[r["t"]],
                        goal_offset=spec["h"],
                        eval_budget=spec["budget"],
                        callables=call,
                    )
                success = bool(result["episode_successes"][0])
                assert list(result["seeds"]) == [r["reset"]] and check == [logged.initial]
                d = dict(
                    row=j,
                    run=file_digest(lock),
                    success=success,
                    actions=np.stack(logged.history).tolist(),
                    initial=logged.initial,
                    first=logged.first,
                    ms=logged.ms,
                    monitor=logged.trace,
                )
                save_json(dest_file, d)
            ok.append(d["success"])
            if j == 0 or j % 10 == 9:
                print(stamp(), task, arm, fit, len(ok), sum(ok), flush=True)
    finally:
        w.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(ARMS), required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--fit", type=int, choices=SEEDS, default=3072)
    run(**vars(p.parse_args()))
