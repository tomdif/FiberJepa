"""Run the upstream PFI evaluation on the installed LeWM checkpoint.

Use all 50 environments. For the reference, wrap get_action only to log inputs,
commands and time. For a learned phase fit, replace only get_action, letting
upstream select the episodes, goals and score. This check uses no random prefix.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import read, stamp
from .omni_v12_pfi_eval import hash_pair
from .omni_v12_pfi_split import OUT, REV, SEEDS, UP

CHECKPOINT = Path("/root/fiber-one/data/lewm/reacher")
ROOT = OUT.parent / "lewm_vector"


def images(v):
    x = np.asarray(v)
    if x.ndim == 5:
        x = x[:, -1]
    assert x.dtype == np.uint8 and x.shape == (50, 224, 224, 3), x.shape
    return x


class Tracker:
    def __init__(self, fit):
        self.fit = fit
        self.valid = []
        self.commands = []
        self.cost = []
        self.predictions = []
        self.initial = None
        self.weights = None
        self.scores = None
        if fit:
            from .omni_v12_pfi_phase import select

            agent, self.weights = select("reacher", "harmonic", fit)
            import copy

            self.items = [copy.copy(agent) for _ in range(50)]
            self.queue = []

    def policy(self, original):
        def get(info):
            if self.initial is None:
                x = images(info["pixels"])
                g = images(info["goal"])
                self.initial = [hash_pair(a, b) for a, b in zip(x, g, strict=True)]
            t = time.monotonic()
            if self.fit:
                if not self.commands:
                    for actor, goal in zip(self.items, g, strict=True):
                        actor.reset(goal)
                if not self.queue:
                    batch = images(info["pixels"])
                    out = [actor.decide(rgb) for actor, rgb in zip(self.items, batch, strict=True)]
                    self.queue = list(np.stack(out, axis=1))
                u = self.queue.pop(0)
            else:
                dead = np.asarray(info.get("terminated", np.zeros(50)), bool).reshape(50).copy()
                u = original(info)
            self.cost.append(time.monotonic() - t)
            v = np.asarray(u)
            assert v.shape == (50, 2)
            if self.fit:
                dead = np.zeros(50, bool)
            assert np.isfinite(v[~dead]).all()
            assert np.isnan(v[dead]).all() or self.fit
            self.valid.append((~dead).copy())
            # Only the serialized copy pads terminated slots. Return the
            # exact, unmodified output of the reference planner to SWM.
            self.commands.append(np.where(dead[:, None], 0, v))
            if len(self.commands) % 25 == 1:
                print(stamp(), "step", len(self.commands), "seconds", round(self.cost[-1], 3), flush=True)
            return u

        return get


def run(seed, setting, fit):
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
    key = "lewm" if fit == 0 else f"harmonic_{fit}"
    out = ROOT / key / f"{setting}_{seed:02}"
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "score.json").exists()
    track = Tracker(fit)
    source = Path(__file__)
    spec = dict(
        source=file_digest(source),
        revision=REV,
        upstream=file_digest(Path(evaluate.__file__)),
        ckpt=file_digest(CHECKPOINT / "weights.pt"),
        cfg=file_digest(CHECKPOINT / "config.json"),
        solver=file_digest(UP / "pfi/configs/eval/solver/cem.yaml"),
        seed=seed,
        fit=fit,
        weights=track.weights,
        setting=setting,
    )
    if (out / "run.json").exists():
        assert read(out / "run.json") == spec
    else:
        save_json(out / "run.json", spec)
    original = swm.World.evaluate

    def logged(world, *a, **kw):
        initial = world.policy.get_action
        with patch.object(world.policy, "get_action", track.policy(initial)):
            tic = time.monotonic()
            metrics = original(world, *a, **kw)
            track.elapsed = time.monotonic() - tic
        track.scores = np.asarray(metrics["episode_successes"], dtype=bool)
        return metrics

    argv = [
        "pfi.evaluate",
        "--config-name=reacher.yaml",
        f"policy={CHECKPOINT}",
        f"out_dir={out.resolve()}",
        f"seed={seed}",
        "eval.goal_offset_steps=25",
        "eval.eval_budget=" + ("100" if setting == "cross" else "50"),
        "goal_mode=" + ("cross" if setting == "cross" else "same"),
        f"hydra.run.dir={out.resolve()}/hydra",
    ]
    with patch.object(swm.World, "evaluate", logged), patch.object(sys, "argv", argv):
        import runpy

        runpy.run_module("pfi.evaluate", run_name="__main__")
    assert track.scores.shape == (50,)
    outp = dict(
        lock=file_digest(out / "run.json"),
        episodes=file_digest(out / "episodes.json"),
        duration=track.elapsed,
        valid=np.stack(track.valid).tolist(),
        seconds=track.cost,
        initial=track.initial,
        actions=np.stack(track.commands).tolist(),
        success=track.scores.tolist(),
        peak=torch.cuda.max_memory_allocated(),
    )
    save_json(out / "score.json", outp)
    print(stamp(), key, setting, seed, int(track.scores.sum()), track.elapsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fit", type=int, choices=[0, *SEEDS], required=True)
    p.add_argument("--setting", choices=["off", "cross"], required=True)
    p.add_argument("--seed", type=int, choices=range(1, 11), required=True)
    run(**vars(p.parse_args()))
