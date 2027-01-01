"""Fresh, matched contact tasks. Fixed and geometry-adaptive impulsive controllers."""

import time
from pathlib import Path

import cv2
import numpy as np

from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read
from .omni_v12_fixed_snapshot import hash_arrays

BASE = ROOT / "contact"
import argparse

import torch

from . import omni_v12_inertia as inertia
from . import omni_v12_inertia_views as views
from . import omni_v12_momentum as momentum
from . import omni_v12_tap_guide as landing


def run(a):
    from . import omni_v10_pusht_screened_contact_test as screen

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net, model = inertia.load(a.fit)
    rule = a.rule
    OUT = inertia.OUT / f"dev/guided_{rule}_{a.fit}"
    spec = dict(
        n=20,
        rules=[rule],
        source=file_digest(Path(__file__)),
        model=model,
        budget=20,
        schedule=file_digest(Path(landing.__file__)),
        actor=file_digest(Path(momentum.__file__)),
        view=file_digest(Path(views.__file__)),
        screen=file_digest(Path(screen.__file__)),
    )
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "plan.json").exists():
        assert read(OUT / "plan.json") == spec
    else:
        save_json(OUT / "plan.json", spec)
    for j, (name, factory) in enumerate(screen.make_five_contact_worlds()):
        if j not in (1, 2, 3):
            continue
        env = factory()
        R, details = landing.fit(j)
        from .omni_v12_tap_fit import load

        net, meta = load(a.fit, "shuffle" if rule == "shuffle" else "paired")
        details.update(weights=meta["sha"])
        save_json(OUT / f"support_{j}.json", details)
        print("calibration", name, details["n"], R, flush=True)
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        try:
            probe = read(BASE / "directional_dev" / name / "starts.json")
            assert len(probe["accepted_seeds"]) == 20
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
                        actor = landing.Memory(net, rule, R)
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
                                    estimate=actor.prev.tolist() if actor.view.ok else None,
                                    initial_target=actor.view.goal.tolist() if actor.view.ok else None,
                                    engaged=getattr(actor, "engaged", None) if actor.view.ok else None,
                                    forecast=actor.estimate,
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
    p.add_argument("--fit", type=int, default=3072)
    p.add_argument(
        "--rule",
        choices=["blend", "guard", "speed", "direction", "replace", "shuffle"],
        required=True,
    )
    run(p.parse_args())
