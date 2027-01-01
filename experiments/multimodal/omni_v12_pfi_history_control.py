"""Extra direct policy control with expert history on PFI cross tasks.

This is a new protocol for the public Direct model. Keep a causal rolling
five-action history with a raw zero initial fill. Evaluate both released and
corrected planner implementations, using their actual get_action method.
The history arm receives the five primitive actions strictly before the
initial sample. PushT starts have repeated reset seeds in this control.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.preprocessing import StandardScaler

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_eval import hash_pair
from .omni_v12_pfi_lewm_vector import images
from .omni_v12_pfi_split import BASE, FILES, OUT, REV, SEEDS, UP

ROOT = OUT.parent / "history_control"
MODELS = {
    "release": ("v12_sadl_release", "90214cd87277db93073e35306256fa56106785da"),
    "aligned": ("v12_sadl", "f6f14086499e41e28d7469be1838979d24767573"),
}


class Tracker:
    def __init__(self, fit, method, task):
        self.task = task
        self.dim = 5 if task == "cube" else 2
        self.physics = None
        self.read_state = None
        self.cost = []
        self.initial = None
        self.queue = []
        self.commands = []
        self.method = method
        self.fit = fit
        self.model = None
        self.scores = None
        if method == "omni":
            import copy

            if task == "cube":
                from .omni_v12_pfi_repaint import select

                agent, self.weights = select(task, "repaint", fit)
            elif task == "tworoom":
                from .omni_v12_pfi_plans import load

                agent, self.weights = load(task, "open", fit)
            elif task == "pusht":
                from .omni_v12_pfi_finish import load

                agent, self.weights = load(fit, "switch")
            else:
                raise ValueError(task)
            self.agents = [copy.deepcopy(agent) for _ in range(50)]
            return
        key, rev = MODELS[method]
        repo = Path("scratch") / key
        assert (
            subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip() == rev
        )
        subprocess.run(["git", "-C", str(repo), "diff", "--quiet", "HEAD", "--", "."], check=True)
        ref = Path(
            f"scratch/CLEAR-LeWM/results/v1.0.0/runs/intact-single_task-{fit}-direct-{task}-strict-1.json"
        )
        source = read(ref)
        folder = Path("scratch/v12_sadl_assets") / task / str(fit)
        ckpt = folder / "weights_epoch_1.pt"
        config = folder / "config.json"
        meta = source["checkpoint"]
        assert file_digest(ckpt) == meta["source"]["sha256"] == meta["runtime_sha256"]
        assert file_digest(config) == meta["config_sha256"]
        import jepa
        import module
        import shared_model

        for dep in (jepa, module, shared_model):
            path = Path(dep.__file__).resolve()
            assert path.parent == (repo / "src/model").resolve()
            if method == "release":
                assert (
                    file_digest(path)
                    == source["imported_sources"]["inputs/sadl-runtime/src/model/" + path.name]
                )
        m = hydra.utils.instantiate(OmegaConf.load(config))
        m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
        self.model = m.eval().requires_grad_(False).cuda()
        assert m.has_intent_actor() and m.actor_warmstart
        with h5py.File(BASE / (FILES[task] + ".h5")) as f:
            u = f["action"][:]
        self.scale = StandardScaler().fit(u[np.isfinite(u).all(axis=1)])
        self.weights = dict(
            model=file_digest(ckpt),
            config=file_digest(config),
            ref=file_digest(ref),
            implementation=rev,
            actor=file_digest(Path(jepa.__file__)),
            mean=self.scale.mean_.tolist(),
            std=self.scale.scale_.tolist(),
            params=sum(p.numel() for p in m.parameters()),
        )

    def policy(self, original):
        @torch.inference_mode()
        def get(info):
            if self.read_state is not None and self.physics is None:
                self.physics = self.read_state()
            start = time.monotonic()
            if self.initial is None:
                x = images(info["pixels"])
                self.goal = images(info["goal"]).copy()
                self.initial = [hash_pair(a, b) for a, b in zip(x, self.goal, strict=True)]
                if self.method == "omni":
                    for a, g in zip(self.agents, self.goal, strict=True):
                        a.reset(g)
            if not self.queue:
                x = images(info["pixels"])
                if self.model is None:
                    actions = np.stack([a.decide(rgb) for a, rgb in zip(self.agents, x, strict=True)], 1)
                else:
                    from pfi.models import preprocess

                    def encode(p):
                        return preprocess(torch.from_numpy(p.copy()).cuda().permute(0, 3, 1, 2))[:, None]

                    history = self.bootstrap if not self.commands else np.stack(self.commands[-5:], axis=1)
                    previous = self.scale.transform(history.reshape(-1, self.dim)).reshape(
                        50, 1, 5 * self.dim
                    )
                    data = dict(
                        pixels=encode(x), goal=encode(self.goal), action=torch.from_numpy(previous).cuda()
                    )
                    u = self.model.get_action(data, horizon=5)
                    assert u.shape == (50, 5, 5 * self.dim)
                    actions = (
                        self.scale.inverse_transform(u.float().cpu().numpy().reshape(-1, self.dim))
                        .reshape(50, 25, self.dim)
                        .transpose(1, 0, 2)
                    )
                assert actions.shape == (25, 50, self.dim) and np.isfinite(actions).all()
                self.queue = list(actions)
            u = self.queue.pop(0)
            self.commands.append(u.copy())
            self.cost.append(time.monotonic() - start)
            return u.copy()

        return get


def run(seed, setting, fit, method, task):
    import stable_pretraining.backbone.utils  # noqa:F401
    import stable_pretraining.data.dataset_stats  # noqa:F401
    import stable_worldmodel as swm
    from pfi import evaluate

    assert Path(evaluate.__file__).resolve() == (UP / "pfi/evaluate.py").resolve()
    assert subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip() == REV
    subprocess.run(["git", "-C", str(UP), "diff", "--quiet", "HEAD", "--", "."], check=True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.21)
    cv2.setNumThreads(1)
    key = f"{method}_{fit}"
    out = ROOT / task / key / f"{setting}_{seed:02}"
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "score.json").exists()
    assert method == "history" or task == "pusht"
    assert setting == "cross"
    track = Tracker(fit, "aligned" if method == "history" else method, task)
    start = np.zeros((50, 5, track.dim), np.float32)
    receipt = None
    if method == "history":
        panel = read(OUT / task / "panels.json")["panels"][f"{50 if task == 'pusht' else 25}_{seed}"]
        receipt = []
        with h5py.File(BASE / (FILES[task] + ".h5")) as db:
            episode = db["episode_idx" if "episode_idx" in db else "ep_idx"]
            for j, (idx, ep, t) in enumerate(
                zip(panel["rows"], panel["episodes"], panel["starts"], strict=True)
            ):
                assert (
                    int(np.asarray(episode[idx]).item()) == ep
                    and int(np.asarray(db["step_idx"][idx]).item()) == t
                )
                n = min(5, t)
                if n:
                    assert np.all(np.asarray(episode[idx - n : idx]) == ep)
                    assert np.array_equal(
                        np.asarray(db["step_idx"][idx - n : idx]).reshape(-1), np.arange(t - n, t)
                    )
                    start[j, -n:] = np.asarray(db["action"][idx - n : idx]).reshape(n, track.dim)
                receipt.append([idx - n, idx, ep])
        assert np.isfinite(start).all()
    track.bootstrap = start
    common = [390271 + seed * 100 + j for j in range(50)] if task == "pusht" else None
    source = Path(__file__)
    spec = dict(
        source=file_digest(source),
        revision=REV,
        upstream=file_digest(Path(evaluate.__file__)),
        method=method,
        task=task,
        history=5 if method != "omni" else 0,
        commands=25,
        seed=seed,
        fit=fit,
        weights=track.weights,
        setting=setting,
        init_range=receipt,
        expert=start.tolist() if receipt else None,
        common_resets=common,
    )
    if (out / "run.json").exists():
        assert read(out / "run.json") == spec
    else:
        save_json(out / "run.json", spec)
    original = swm.World.evaluate

    def logged(world, *a, **kw):
        if task == "pusht":

            def snapshot():
                # Sequestered evaluator diagnostic. Only a digest is stored.
                from .omni_v12_fixed_snapshot import hash_arrays

                out = []
                for slot in world.envs.envs:
                    e = slot.unwrapped
                    out.append(
                        hash_arrays(
                            np.r_[
                                e._get_obs(), e.block.velocity.x, e.block.velocity.y, e.block.angular_velocity
                            ]
                        )
                    )
                return out

            track.read_state = snapshot
        initial = world.policy.get_action
        original_reset = world.reset

        def paired_reset(seed=None, options=None):
            if common is not None:
                assert seed is None
                seed = common.copy()
            return original_reset(seed=seed, options=options)

        with (
            patch.object(world, "reset", paired_reset),
            patch.object(world.policy, "get_action", track.policy(initial)),
        ):
            tic = time.monotonic()
            metrics = original(world, *a, **kw)
            track.elapsed = time.monotonic() - tic
        track.scores = np.asarray(metrics["episode_successes"], dtype=bool)
        return metrics

    argv = [
        "pfi.evaluate",
        f"--config-name={task}.yaml",
        "policy=direct",
        f"out_dir={out.resolve()}",
        f"seed={seed}",
        "eval.goal_offset_steps=" + ("50" if task == "pusht" else "25"),
        "eval.eval_budget=" + str((4 if setting == "cross" else 2) * (50 if task == "pusht" else 25)),
        "goal_mode=" + ("cross" if setting == "cross" else "same"),
        f"hydra.run.dir={out.resolve()}/hydra",
    ]
    with (
        patch.object(swm.World, "evaluate", logged),
        patch.object(sys, "argv", argv),
        patch.object(
            swm.wm.utils,
            "load_pretrained",
            return_value=track.model if track.model is not None else torch.nn.Identity(),
        ),
    ):
        import runpy

        runpy.run_module("pfi.evaluate", run_name="__main__")
    assert track.scores.shape == (50,)
    outp = dict(
        lock=file_digest(out / "run.json"),
        episodes=file_digest(out / "episodes.json"),
        duration=track.elapsed,
        seconds=track.cost,
        initial=track.initial,
        physics=track.physics,
        actions=np.stack(track.commands).tolist(),
        success=track.scores.tolist(),
        peak=torch.cuda.max_memory_allocated(),
    )
    save_json(out / "score.json", outp)
    print(stamp(), key, setting, seed, int(track.scores.sum()), track.elapsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["cube", "pusht", "tworoom", "reacher"], required=True)
    p.add_argument("--fit", type=int, choices=SEEDS, required=True)
    p.add_argument("--setting", choices=["off", "cross"], required=True)
    p.add_argument("--seed", type=int, choices=range(1, 11), required=True)
    p.add_argument("--method", choices=["history", "aligned", "omni"], required=True)
    run(**vars(p.parse_args()))
