"""Matched evaluation after unlabeled calibration on previous episodes.
The evaluation harness selects the corresponding stream for the actor, or a
deliberately mismatched one. No graded action or observation enters training.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_contact_adapt as adapt
from . import omni_v12_contact_core as pivot
from . import omni_v12_contact_impulse as impulse
from . import omni_v12_float_contact as drift
from . import omni_v12_inertia as inertia
from . import omni_v12_inertia_views as views
from . import omni_v12_landing as landing
from . import omni_v12_momentum as momentum
from . import omni_v12_pooled_contact as pooled
from . import omni_v12_skim as skim
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_fixed_snapshot import hash_arrays

BASE = ROOT / "contact"


def run(seed, part):
    from . import omni_v10_pusht_screened_contact_test as screen

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    OUT = inertia.OUT / f"adapt/skim/s{seed}_p{part}"
    net, w = inertia.load(seed)
    saved = {name: [adapt.restore(seed, j, name) for j in range(5)] for name in ["adapt"]}
    spec = dict(
        model=w,
        adapters={k: [r["sha"] for _, r in entries] for k, entries in saved.items()},
        fit=seed,
        part=part,
        modules={
            k: file_digest(Path(v.__file__))
            for k, v in [
                ("inertia", inertia),
                ("contact_adapt", adapt),
                ("inertia_views", views),
                ("momentum", momentum),
                ("landing", landing),
                ("skim", skim),
                ("pooled_contact", pooled),
                ("float_contact", drift),
            ]
        },
        n=50,
        primary="Delay release versus pooled frame on 250 screened starts. Identical rotation calibration from 24 support episodes. Compare the previous adapted planner with two live probes, pooled-frame planner and switch without immediate release. For high coasting ratios the new policy uses the analytical branch shared by all fits.",
        rules=["adapt", "pooled", "switch", "delay"],
        budget=20,
        source=file_digest(Path(__file__)),
        pivot=file_digest(Path(pivot.__file__)),
        original=file_digest(Path(impulse.__file__)),
        screen=file_digest(Path(screen.__file__)),
        seed=31027000,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "plan.json").exists():
        assert read(OUT / "plan.json") == spec
    else:
        save_json(OUT / "plan.json", spec)
    for j, (name, factory) in enumerate(screen.make_five_contact_worlds()):
        if j % 2 != part:
            continue
        env = factory()
        model = saved["adapt"][j][0]
        context, receipt = skim.fit(j)
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        try:
            save_json(folder / "support.json", receipt)
            probe = screen.collect_screened_seeds(env, seed_start=spec["seed"] + 2000 * j, n_keep=spec["n"])
            assert set(probe["accepted_seeds"]).isdisjoint(
                read(BASE / "directional_dev" / name / "starts.json")["accepted_seeds"]
            )
            assert min(probe["accepted_seeds"]) >= 31027000
            save_json(folder / "starts.json", probe)
            print(name, probe["considered"], probe["zero_action_wins"], probe["zero_action_drift_gt5"])
            scores = []
            for i, seed in enumerate(probe["accepted_seeds"]):
                dest = folder / f"task_{i:03d}.json"
                if dest.exists():
                    row = read(dest)
                    assert row["seed"] == seed and row["protocol"] == file_digest(OUT / "plan.json")
                else:
                    initial = None
                    data = {}
                    for rule in spec["rules"]:
                        x, g, _ = env.reset_task(seed=seed)
                        state = env.u._get_obs().copy()
                        key = hash_arrays(x, g, state, env._goal_ref)
                        if initial is None:
                            initial = key
                        assert key == initial
                        if rule == "adapt":
                            actor = landing.Landing(model, "tap")
                        elif rule == "pooled":
                            actor = pooled.Memory(model, "pooled", context[0])
                        else:
                            actor = skim.Memory(model, rule, context)
                        trace = []
                        tic = time.perf_counter()
                        actor.start(x, g)
                        for t in range(spec["budget"]):
                            if t:
                                tic = time.perf_counter()
                            u = actor.act(x)
                            ms = (time.perf_counter() - tic) * 1e3
                            assert np.isfinite(u).all() and np.max(abs(u)) <= 1.0
                            x, _, _ = env.step_policy_action(u)
                            d, w = screen.pusht_pose_err(env.u._get_obs(), env._goal_ref)
                            trace.append(
                                dict(
                                    action=u.tolist(),
                                    ms=ms,
                                    distance=d,
                                    angle=w,
                                    success=bool(d < 28 and w < 0.45),
                                )
                            )
                        data[rule] = dict(
                            trace=trace,
                            hold=all(e["success"] for e in trace[-3:]),
                            ever=any(e["success"] for e in trace),
                            calibration=actor.rot.tolist(),
                        )
                    row = dict(
                        seed=seed, initial=initial, metrics=data, protocol=file_digest(OUT / "plan.json")
                    )
                    save_json(dest, row)
                scores.append([int(row["metrics"][m]["hold"]) for m in spec["rules"]])
                if (i + 1) % 10 == 0:
                    print(name, i + 1, np.sum(scores, 0))
        finally:
            env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, choices=[3072, 3073, 3074], required=True)
    p.add_argument("--part", type=int, choices=[0, 1], required=True)
    a = p.parse_args()
    run(a.seed, a.part)
