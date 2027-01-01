"""Registered evaluation of a grasp and slide on new fixed Cube tasks.

Open uses the exact command sequence executed by the paired closed-gripper
controller, clipping the grip channel to keep it open. It only measures the
effect of that intervention for a fixed sequence of motor commands.
"""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
from time import gmtime, strftime
from types import SimpleNamespace

import numpy as np
import torch

from . import omni_v8_autonomous_physics as world
from . import omni_v12_fixed as fixed
from . import omni_v12_fixed_snapshot as resets
from . import omni_v12_fixed_transport as transport
from .omni_v12_cache import file_digest, save_json
from .omni_v12_control import mlp
from .omni_v12_cycle import ROOT, read
from .omni_v12_fixed import ClosingPoint
from .omni_v12_fixed_transport import Transport
from .omni_v12_reach import load_model

SEEDS = list(range(5200000, 5200200))


def run(a):
    import cv2

    from . import omni_v8_autonomous_physics as v8

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    from . import omni_v12_fixed_snapshot as snapshot

    model, _ = load_model(a.model, "cpu")
    ck = torch.load(a.approach, weights_only=True, map_location="cpu")
    if ck["meta"]["model_sha"] != file_digest(a.model):
        raise RuntimeError("Wrong readout")
    head = mlp(256, 3, 512)
    head.load_state_dict(ck["network"])
    actor_class = ClosingPoint if a.variant == "stage" else Transport
    actor = actor_class(model.encoder, head.eval(), ck["motion"], a.variant, a.offset, a.extension)

    env = v8.UnfamiliarPhysicsEnv(next(w for w in v8.UNFAMILIAR_WORLDS if w.name == "cube_ice_rot90"))
    seeds = SEEDS
    a.out.mkdir(exist_ok=True, parents=True)
    args = dict(
        model=file_digest(a.model),
        head=file_digest(a.approach),
        variant=a.variant,
        offset=a.offset,
        extension=a.extension,
        seeds=seeds,
        split=a.split,
        budget=48,
        source=file_digest(Path(__file__)),
        controller=file_digest(Path(transport.__file__)),
        base=file_digest(Path(fixed.__file__)),
        environment=file_digest(Path(v8.__file__)),
        snapshot=file_digest(Path(snapshot.__file__)),
    )
    if (a.out / "plan.json").exists() and json.loads((a.out / "plan.json").read_text()) != args:
        raise RuntimeError("Changed protocol")
    save_json(a.out / "plan.json", args)
    prior = []
    try:
        for seed in seeds:
            f = a.out / f"trial_{seed}.json"
            np.random.seed(seed)
            env.u.np_random = np.random.default_rng(seed)
            im, goal, _ = env.reset_task(seed=seed)
            im, goal, identity, restored = snapshot.restore(env, a.snapshots / a.split, seed, im, goal)
            if f.exists():
                row = json.loads(f.read_text())
                if identity != row["identity"]:
                    raise ValueError("Different initial state")
                prior.append(row)
                continue
            if a.variant == "open":
                paired = read(a.out.parent / "drag" / f"trial_{seed}.json")
                if paired["identity"] != identity:
                    raise ValueError("Bad start")
                commands = np.asarray(paired["actions"], dtype=np.float32).copy()
                commands[:, 4] = np.minimum(commands[:, 4], -0.16)
            else:
                actor.reset(im, goal)
            data = env.u.data
            m = env.u.model
            cube_id = m.body("object_0").id
            arm_ids = {i for i in range(m.nbody) if m.body(i).name.startswith("ur5e/")}

            def object_xyz():
                return data.joint("object_joint_0").qpos[:3].copy()

            def pinch():
                return data.site("ur5e/robotiq/pinch").xpos.copy()

            start = object_xyz()
            assert np.linalg.norm(start - env._goal_ref) >= 0.075
            info = dict(initial=start.tolist(), goal=env._goal_ref.tolist(), wrist=pinch().tolist())
            telemetry = []
            actions = []
            hold = best = 0
            for t in range(48):
                if a.variant == "open":
                    u = commands[t]
                else:
                    u = actor.decide(im)
                im, ok, dist = env.step_policy_action(u)
                actions.append(u.tolist())
                hold = hold + 1 if dist <= 0.04 else 0
                best = max(best, hold)
                touched = any(
                    (m.geom_bodyid[c.geom1] == cube_id and m.geom_bodyid[c.geom2] in arm_ids)
                    or (m.geom_bodyid[c.geom2] == cube_id and m.geom_bodyid[c.geom1] in arm_ids)
                    for c in data.contact
                )
                telemetry.append(
                    dict(
                        cube=object_xyz().tolist(),
                        pinch=pinch().tolist(),
                        touch=touched,
                        dist=float(dist),
                        shift=float(np.linalg.norm(object_xyz()[:2] - start[:2])),
                    )
                )
            row = dict(
                detached=not any(e["touch"] for e in telemetry[-2:]),
                final4=all(e["dist"] <= 0.04 for e in telemetry[-4:]),
                final4_detached=all(e["dist"] <= 0.04 and not e["touch"] for e in telemetry[-4:]),
                seed=seed,
                identity=identity,
                restored=restored,
                positions=info,
                evaluator=telemetry,
                actions=actions,
                visual=None if a.variant == "open" else dict(meta=actor.meta, trace=actor.trace),
                touch=any(k["touch"] for k in telemetry),
                moved=max(k["shift"] for k in telemetry) >= 0.005,
                hold=best,
                hit=best > 0,
                hold4=best >= 4,
                final=telemetry[-1]["dist"] <= 0.04,
                best=min(k["dist"] for k in telemetry),
            )
            save_json(f, row)
            prior.append(row)
            if len(prior) == 1 or len(prior) % 5 == 0:
                print(a.variant, len(prior), totals(prior), flush=True)
    finally:
        env.close()
    save_json(
        a.out / "summary.json",
        dict(plan=file_digest(a.out / "plan.json"), n=len(prior), scores=totals(prior)),
    )


def totals(rows):
    return {
        k: sum(int(row[k]) for row in rows)
        for k in ("touch", "moved", "hit", "hold4", "final", "detached", "final4", "final4_detached")
    }


def confirm():
    r = ROOT / "fixed_transport"
    dest = r / "registered_v1"
    dest.mkdir(exist_ok=True)
    lock = (dest / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    development = r / "dev_pulses/drag_0"
    ctrl = read(development / "controller.json")
    cfg = read(development / "plan.json")
    assert ctrl["script"] == file_digest(Path(transport.__file__)) and ctrl["evaluator"] == file_digest(
        Path(fixed.__file__)
    )
    assert read(development / "summary.json")["scores"]["final"] == 30
    model = ROOT / "cube/coherence_s0/model_5000.pt"
    head = ROOT / "cube/closure_s0/approach.pt"
    assert cfg["model"] == file_digest(model) and cfg["head"] == file_digest(head)
    assert cfg["environment"] == file_digest(Path(world.__file__)) and cfg["snapshot"] == file_digest(
        Path(resets.__file__)
    )
    arms = {"drag": 0.0, "open": 0.0, "stage": 1.8}
    protocol = dict(
        source=file_digest(Path(__file__)),
        dev=cfg,
        policy=ctrl,
        arms=arms,
        seeds=SEEDS,
        primary="relative change in final success at 40mm vs stage, identical starts, 48 commands",
        secondary=[
            "max consecutive hold >=4",
            "last four steps in tolerance with no sampled contact",
            "open: same planar and height commands with positive grip suppressed",
        ],
    )
    reg = dest / "lock.json"
    if not reg.exists():
        if any(dest.glob("*/trial_*.json")):
            raise ValueError("nonempty")
        save_json(reg, dict(registered=strftime("%Y-%m-%dT%H:%M:%SZ", gmtime()), protocol=protocol))
    if read(reg)["protocol"] != protocol:
        raise ValueError("Changed protocol")
    print("Registered", reg, file_digest(reg), flush=True)
    for arm, extension in arms.items():
        run(
            SimpleNamespace(
                variant=arm,
                offset=2.7,
                extension=extension,
                model=model,
                approach=head,
                out=dest / arm,
                snapshots=dest / "resets",
                split="fresh",
            )
        )


if __name__ == "__main__":
    confirm()
