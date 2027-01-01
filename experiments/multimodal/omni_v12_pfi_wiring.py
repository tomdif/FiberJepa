"""A single coded command block to identify a hidden signed wiring in simulation.

Every controller pays the same ten startup commands. Measure the improvement
from interpreting their effect in the learned visual phase representation.
Compare an uncorrected policy and a privileged wiring control. No real actuators.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from . import omni_v12_pfi_echo as echo
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_compound import frozen as frozen_base
from .omni_v12_pfi_eval import Adapter, image, pair_extract
from .omni_v12_pfi_repeat import state
from .omni_v12_pfi_split import BASE, FILES, OUT, SEEDS, UP, derange, register, times

ARMS = {"reacher": ["infer", "ignore", "oracle"]}
FOLDER = OUT.parent / "wiring"


def manifest(task):
    data, _ = register(task)
    index = read(OUT.parent / task / "index.json")
    allowed = index["splits"]["reserve"]

    assert not set(allowed) & set(data["train"])
    previous = read(OUT.parent / "revisit" / task / "plan.json")
    rem = sorted(set(allowed) - set(data["excluded"]) - {r["episode"] for r in previous["rows"]})
    h, budget, _ = times(task, "cross")
    rng = np.random.default_rng(8911493)
    with h5py.File(BASE / (FILES[task] + ".h5")) as f:
        k = "episode_idx" if "episode_idx" in f else "ep_idx"
        episodes = np.asarray(f[k]).reshape(-1)
        start = np.asarray(f["step_idx"]).reshape(-1)
        labels, lengths = np.unique(episodes, return_counts=True)
        assert np.array_equal(labels, np.arange(len(labels)))
        assert np.all(start[np.where(start == 0)[0]] == 0) and len(np.where(start == 0)[0]) == len(labels)
    rem = [r for r in rem if lengths[r] > h]
    ids = rng.choice(rem, size=200, replace=False)
    starts = rng.integers(0, lengths[ids] - h)
    wiring = rng.permutation(np.tile(np.arange(8), 25))
    rows = []
    for block in range(4):
        seq = 65489 + block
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
                    reset=837603 + a,
                    pair_seed=seq,
                    code=int(wiring[a]),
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
        primary="Infer vs ignore over 200 fresh episodes with balanced random signed motor permutations. Privileged oracle knows the wiring. Ten startup commands then 100 commands, 25 per observation. The same pulse is charged in all arms.",
    )

    dest = FOLDER / task
    dest.mkdir(exist_ok=True, parents=True)
    f = dest / "plan.json"
    if f.exists():
        assert read(f) == spec
    else:
        save_json(f, spec)
    return spec


def frozen(fn, r):
    # Pass native Python integers to Gymnasium. The original reserve
    # attempt failed on the first reset before any episode was evaluated.
    wrapped = frozen_base(fn, r)

    def extract(*args):
        x, g, v = wrapped(*args)
        x["seed"] = np.array([int(r["reset"])], dtype=object)
        return x, g, v

    return extract


def group():
    return np.stack([np.diag([i, j])[::d] for d in (1, -1) for i in (1, -1) for j in (1, -1)]).astype("f")


def probe():
    z = np.zeros((10, 2), dtype=np.float32)
    z[:5] = [0.94, 0.31]
    return z


def identify(delta, rates):
    # Compare eight predicted goal-independent phase shifts. The shoulder
    # can turn freely. Elbow excursion can be limited at the stops.
    effect = np.einsum("i,bij->bj", probe().sum(0), group()) * rates[None]
    residual = np.arctan2(np.sin(delta - effect), np.cos(delta - effect))
    return int(np.argmin((residual**2 * np.array([1.0, 0.58])).sum(1)))


class Decoder:
    def __init__(self, actor, method, known=None):
        assert (method == "oracle") == (known is not None)
        self.inner, self.method, self.known = actor, method, known
        self.estimate = None
        self.delta = None

    def start(self, x):
        self.first = self.inner.agent.encode(x)

    def reset(self, g):
        self.inner.reset(g)

    def decide(self, x):
        if self.estimate is None:
            self.delta = self.inner.agent.encode(x) - self.first
            prediction = identify(self.delta, np.diag(self.inner.agent.gain))
            self.estimate = {"infer": prediction, "ignore": 0, "oracle": self.known}[self.method]
        return self.inner.decide(x) @ group()[self.estimate].T


class Driver(Adapter):
    def __init__(self, actor, code):
        self.code = code
        self.trace = []
        super().__init__(actor, probe(), 25)

    def set_env(self, env):
        self.monitor = env.envs[0].unwrapped

    def get_action(self, info):
        if len(self.history) == 0:
            self.actor.start(image(info, "pixels"))
        if len(self.history) in [0, 10]:
            self.trace.append(state(self.monitor, "reacher").tolist())
        u = super().get_action(info)
        return u @ group()[self.code]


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
    agent, meta = echo.select(task, "echo", fit)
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
                "pfi_compound",
                "pfi_phase",
                "pfi_echo",
                "pfi_phase_control",
                "pfi_elbow",
                "pfi_winding",
                "pfi_harmonic",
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
                controller = Decoder(agent, arm, r["code"] if arm == "oracle" else None)
                logged = Driver(controller, r["code"])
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
                    estimate=controller.estimate,
                    delta=None if controller.delta is None else controller.delta.tolist(),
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
