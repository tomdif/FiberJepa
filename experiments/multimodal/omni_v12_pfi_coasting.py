"""Continuous unannounced motor rotations with causal updates in simulation.
All methods pay for the initial pulse. World-frame commands saturate in the
original action box. The decoder receives only RGB, past commands and a goal.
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

ARMS = {"reacher": ["online", "paused", "filter", "oracle"]}
FOLDER = OUT.parent / "coasting"


def manifest(task):
    data, _ = register(task)
    index = read(OUT.parent / task / "index.json")
    allowed = index["splits"]["reserve"]

    assert not set(allowed) & set(data["train"])
    previous = read(OUT.parent / "revisit" / task / "plan.json")
    wired = read(OUT.parent / "wiring" / task / "plan.json")
    third = read(OUT.parent / "bearing" / task / "plan.json")
    rem = sorted(
        set(allowed)
        - set(data["excluded"])
        - {r["episode"] for r in previous["rows"] + wired["rows"] + third["rows"]}
    )
    h, budget, _ = times(task, "cross")
    rng = np.random.default_rng(8176659)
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
    wiring = rng.uniform(-np.pi, np.pi, size=200)
    rows = []
    for block in range(4):
        seq = 71369 + block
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
                    reset=681574 + a,
                    pair_seed=seq,
                    angle=float(wiring[a]),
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
        primary="Use the first calibration image after three passive ticks versus at reset. Identical ten-command startup, continuous rotations, three fits and 200 unused episodes. Filter additionally inverts the learned finite-memory action response during calibration.",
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


def rotation(rad):
    c, s = np.cos(rad), np.sin(rad)
    return np.asarray([[c, s], [-s, c]], np.float32)


def probe():
    z = np.zeros((10, 2), dtype=np.float32)
    z[3:8] = [0.94, 0.31]
    return z


def wrap(theta):
    return np.arctan2(np.sin(theta), np.cos(theta))


def phase_change(prev, now, actual, rates, estimate):
    # Select the lift nearest the current model's forecast, before inferring
    # the rotation. No score or true action transform enters this step.
    expected = np.clip(actual @ rotation(estimate), -1, 1).sum(0) * rates
    phase = expected + wrap(now - prev - expected)
    return phase / rates


def angle_between(a, b):
    return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))


def undo_lag(shift, bank):
    # The tail in training is the initial action history minus the final
    # history. With an initial rest, only the final history contributes.
    # All five nonzero inputs are identical. Eliminate the common gain in
    # closed form before solving for the rotation of the input vector.
    gain = np.eye(2) - bank[2:7].mean(0)
    if np.linalg.cond(gain) > 4:
        return shift
    return np.linalg.solve(gain.T, shift)


class Decoder:
    def __init__(self, actor, method, known=None):
        assert (method == "oracle") == (known is not None)
        self.inner, self.method, self.known = actor, method, known
        self.prev = None
        self.sent = probe()
        self.angle = None
        self.updates = []
        self.precision = 0.0

    def start(self, x):
        self.prev = self.inner.agent.encode(x)
        self.initial = self.prev.copy()

    def reset(self, g):
        self.inner.reset(g)

    def decide(self, x):
        z = self.inner.agent.encode(x)
        rates = np.diag(self.inner.agent.gain)
        cmd = self.sent.sum(0)
        if self.angle is None:
            shift = wrap(z - self.prev) / rates
            if self.method == "filter":
                shift = undo_lag(shift, self.inner.agent.net.filter.detach().numpy())
            guess = angle_between(cmd, shift)
            self.angle = {"oracle": self.known, "online": guess, "filter": guess, "paused": guess}[
                self.method
            ]
            self.precision = float(cmd @ cmd)
        else:
            shift = phase_change(self.prev, z, self.sent, rates, self.angle)
            actual = np.clip(self.sent @ rotation(self.angle), -1, 1).sum(0)
            guess = angle_between(actual, shift)
            if (
                self.method != "oracle"
                and np.linalg.norm(actual) > 2
                and 0.55 < np.linalg.norm(shift) / np.linalg.norm(actual) < 1.6
            ):
                # A joint against its end stop gives a biased observation.
                # Limit each adjustment and trust longer movements more.
                strength = min(155.0, float(actual @ actual))
                self.angle = float(
                    wrap(self.angle + strength / (strength + self.precision) * np.clip(guess, -0.28, 0.28))
                )
                self.precision += strength
        self.prev = z
        self.updates.append(dict(angle=self.angle, phase=z.tolist(), shift=shift.tolist(), estimate=guess))
        self.sent = np.clip(self.inner.decide(x) @ rotation(self.angle).T, -1, 1)
        return self.sent


class Driver(Adapter):
    def __init__(self, actor, code):
        self.code = code
        self.trace = []
        super().__init__(actor, probe(), 25)

    def set_env(self, env):
        self.monitor = env.envs[0].unwrapped

    def get_action(self, info):
        if len(self.history) == (0 if self.actor.method in ["online", "oracle"] else 3):
            self.actor.start(image(info, "pixels"))
        if len(self.history) in [0, 3, 10]:
            self.trace.append(state(self.monitor, "reacher").tolist())
        u = super().get_action(info)
        return np.clip(u @ rotation(self.code), -1, 1)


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
        assert w.envs.action_space.shape[-1] == 2
        for j, r in enumerate(spec["rows"]):
            dest_file = dest / f"row_{j:03}.json"
            if dest_file.exists():
                d = read(dest_file)
                assert d["run"] == file_digest(lock) and d["row"] == j
            else:
                controller = Decoder(agent, arm, r["angle"] if arm == "oracle" else None)
                logged = Driver(controller, r["angle"])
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
                    updates=controller.updates,
                    initial_phase=controller.initial.tolist() if controller.updates else None,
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
