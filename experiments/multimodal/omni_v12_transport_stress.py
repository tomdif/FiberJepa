"""Freeze three independent approach fits, then vary actuation and contact conditions.

The evaluator draws random rotations over the full circle, object mass and
inertia multipliers, and friction before any run. Each fit uses identical draws.
The actor remains the original grasp-and-slide controller with no changes.
"""

from __future__ import annotations

import fcntl
import math
import subprocess
import sys
from pathlib import Path
from time import gmtime, strftime
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import omni_v8_autonomous_physics as v8
from . import omni_v12_transport_confirm as scored
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read

FITS = [3072, 3073, 3074]
SEEDS = list(range(6600000, 6600100))


def draw(seed):
    rng = np.random.default_rng(seed + 671)
    return dict(
        rotation_rad=float(rng.uniform(-np.pi, np.pi)),
        mass_ratio=float(np.exp(rng.uniform(0, np.log(10)))),
        friction=float(np.exp(rng.uniform(np.log(0.03), np.log(0.6)))),
    )


class Perturbed(v8.UnfamiliarPhysicsEnv):
    def reset_task(self, seed, horizon_steps=None):
        self.conditions = draw(seed)
        return super().reset_task(seed, horizon_steps)

    def _apply_physics_mods(self):
        super()._apply_physics_mods()
        m = self.u.model
        k = m.body("object_0").id
        for field, ref in [(m.body_mass, self._saved_cube_mass), (m.body_inertia, self._saved_cube_inertia)]:
            field[k] = ref[k] * self.conditions["mass_ratio"]
        m.geom_friction[:, 0] = self.conditions["friction"]

    def _transform_action(self, act):
        angle = self.conditions["rotation_rad"]
        c, s = math.cos(angle), math.sin(angle)
        a = np.asarray(act, dtype=np.float64).copy()
        a[:2] = [c * a[0] - s * a[1], s * a[0] + c * a[1]]
        return a


def run():
    out = ROOT / "fixed_transport/stress_v1"
    out.mkdir(exist_ok=True)
    guard = (out / ".lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ref = ROOT / "cube/replication_v1"
    registered = read(ref / "weights.json")
    models = {s: ref / f"coherence_s{s}/model_5000.pt" for s in FITS}
    paths = {s: out / f"fit_{s}" for s in FITS}
    for s in FITS:
        if file_digest(models[s]) != registered[f"coherence_s{s}"]:
            raise ValueError("Unknown base")
    protocol = dict(
        fits=FITS,
        base={str(s): file_digest(models[s]) for s in FITS},
        primary="final position within 40mm, released for the last four sampled steps with all four in tolerance",
        steps=48,
        variant="drag",
        secondary="20mm and 30mm final distances, final 40mm without release criterion",
        test=[dict(seed=s, **draw(s)) for s in SEEDS],
        source={
            p: file_digest(Path(__file__).with_name("omni_v" + p + ".py"))
            for p in [
                "8_autonomous_physics",
                "12_transport_stress",
                "12_reach",
                "12_transport_confirm",
                "12_fixed_transport",
                "12_fixed",
                "12_fixed_snapshot",
            ]
        },
    )
    plan = out / "plan.json"
    if not plan.exists():
        save_json(plan, dict(protocol=protocol, registered=strftime("%Y-%m-%dT%H:%M:%SZ", gmtime())))
    if read(plan)["protocol"] != protocol:
        raise ValueError("modified plan")
    print("Registered", file_digest(plan), flush=True)
    heads = {}
    for s in FITS:
        if not (paths[s] / "approach.json").exists():
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "experiments.multimodal.omni_v12_reach",
                    "--model",
                    str(models[s]),
                    "--seed",
                    str(s),
                    "--out",
                    str(paths[s]),
                ],
                check=True,
            )
        conf = read(paths[s] / "approach.json")
        assert (
            conf["model_sha"] == file_digest(models[s])
            and conf["seed"] == s
            and conf["sha"] == file_digest(paths[s] / "approach.pt")
        )
        heads[str(s)] = conf["sha"]
    lock = out / "heads.json"
    if not lock.exists():
        save_json(lock, heads)
    if read(lock) != heads:
        raise ValueError("changed head")
    with patch.object(scored, "SEEDS", SEEDS), patch.object(v8, "UnfamiliarPhysicsEnv", Perturbed):
        for s in FITS:
            print("Testing", s, flush=True)
            scored.run(
                SimpleNamespace(
                    variant="drag",
                    offset=2.7,
                    extension=0.0,
                    model=models[s],
                    approach=paths[s] / "approach.pt",
                    out=out / f"drag_s{s}",
                    snapshots=out / "resets",
                    split="random",
                )
            )


if __name__ == "__main__":
    run()
