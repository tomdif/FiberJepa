"""Our own multi-product MuJoCo research split derived from public dev layouts.

Use the released environment factory, action checking, dynamics and grading.
No vendor source changes. No physical robot, official certification or sealed
evaluation. The RGB-D teacher sees its normal observation. Our exported replay
contains front and wrist RGB, commanded targets and hold/done signals.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .omni_v12_piper_record import commands, digest


def save(f, obj):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=1))
    tmp.replace(f)


def read(f):
    return json.loads(f.read_text())


def design(task):
    cases = read(task / "assets/cases_public_dev.json")["cases"]
    products = sorted({int(r["product"].split("_")[1]) for r in cases})
    assert all(1 <= n <= 32 for n in products) and len(cases) == 2 * len(products)
    rows = []
    for j, case in enumerate(cases):
        obj = int(case["product"].split("_")[1])
        panels = (
            [("train", 44, 9171301), ("dev", 1, 9467321), ("test", 3, 9772341)]
            if obj <= 22
            else [("unseen", 4, 9942341)]
        )
        for split, n, sd in panels:
            rng = np.random.default_rng(sd + j)
            # A Latin hypercube covers each marginal evenly without fixing
            # one coordinate to another. The other panels use iid layouts.
            coverage = np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in range(3)], 1)
            for i in range(n):
                if split == "train":
                    a, b, t = 2 * coverage[i] - 1
                    yaw = float(t * 24.0)
                else:
                    a, b = rng.uniform(-0.98, 0.98, 2)
                    yaw = float(rng.uniform(-21, 21))
                xy = np.asarray(case["item_xy_m"]) + np.array([0.035 * a, 0.065 * b])
                seed = sd + 100 * j + i
                rows.append(
                    dict(
                        case,
                        case_id=f"synthetic_{seed}",
                        seed=seed,
                        regime="research",
                        item_xy_m=xy.tolist(),
                        item_yaw_deg=yaw,
                        partition=split,
                        source_case=j,
                        object_number=obj,
                    )
                )
    assert len({r["seed"] for r in rows}) == len(rows)
    assert len({(r["product"], tuple(r["item_xy_m"])) for r in rows}) == len(rows)
    return dict(
        public=digest(task / "assets/cases_public_dev.json"),
        contract=digest(task / "task_contract.yaml"),
        backend=digest(task / "backend.py"),
        teacher=digest(task / "policies/qwen_pickbin.py"),
        source=digest(Path(__file__)),
        rows=rows,
    )


def build(task, config):
    import yaml
    from backend import PiperRetailPickBinBackend

    # This new fixture knows only the explicitly public object/arm
    # combinations in our layout generator.
    assert config == design(task)
    layouts = {r["seed"]: r for r in config["rows"]}

    class Research(PiperRetailPickBinBackend):
        def _resolve_case(self, regime, seed):
            assert regime == "research" and seed in layouts
            return dict(layouts[seed], split="dev")

    contract = yaml.safe_load((task / "task_contract.yaml").read_text())
    assert contract["evaluation"]["backend"] == "backend.py:PiperRetailPickBinBackend"
    return Research(task, contract), int(contract["evaluation"]["max_episode_steps"])


def key(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def run(args):
    from policies.qwen_pickbin import build_policy

    cfg = design(args.task)
    out = args.out
    lock = out / "layout.json"
    if args.lock:
        if lock.exists():
            assert read(lock) == cfg
        else:
            save(lock, cfg)
        return
    assert read(lock) == cfg
    env, limit = build(args.task, cfg)
    tic = time.monotonic()
    try:
        for case in cfg["rows"]:
            if case["partition"] != "train" or (case["seed"] - 9171301) % 12 != args.case:
                continue
            seed = case["seed"]
            dest = out / "replay" / f"{seed}.npz"
            receipt = dest.with_suffix(".json")
            if receipt.exists():
                assert read(receipt)["archive"] == digest(dest)
                continue
            dest.parent.mkdir(exist_ok=True, parents=True)
            obs = env.reset("research", seed)
            policy = build_policy(env.task_info())
            policy.reset(env.task_info())
            initial = obs.cameras["front"].rgb.copy()
            rgb = []
            wrists = []
            idx = []
            actions = []
            flags = []
            try:
                for t in range(limit):
                    if t % 100 == 0:
                        im = obs.cameras["front"].rgb
                        rgb.append(im[::4, ::4].copy())
                        wrists.append(
                            np.stack(
                                [obs.cameras[k].rgb[::4, ::4].copy() for k in ["left_wrist", "right_wrist"]]
                            )
                        )
                        idx.append(t)
                    u = policy.act(obs)
                    actions.append(commands(u))
                    flags.append((u.hold, u.done))
                    obs, done = env.step(u)
                    if done:
                        break
                final = obs.cameras["front"].rgb.copy()
                rgb.append(final[::4, ::4].copy())
                wrists.append(
                    np.stack([obs.cameras[k].rgb[::4, ::4].copy() for k in ["left_wrist", "right_wrist"]])
                )
                idx.append(len(actions))
                grade = env.grade()
            finally:
                policy.close()
            actions = np.stack(actions)
            assert np.isfinite(actions).all() and initial.shape == (480, 640, 3)
            with dest.open("wb") as f:
                np.savez_compressed(
                    f,
                    initial=initial,
                    final=final,
                    rgb=np.stack(rgb),
                    wrist=np.stack(wrists),
                    idx=idx,
                    actions=actions,
                    flags=flags,
                )
            save(
                receipt,
                dict(
                    archive=digest(dest),
                    layout=digest(lock),
                    initial=key(initial),
                    steps=len(actions),
                    success=bool(grade.success),
                    safe=bool(grade.safety_passed),
                ),
            )
            print(
                "sim",
                args.case,
                seed,
                len(actions),
                int(grade.success),
                int(grade.safety_passed),
                round(time.monotonic() - tic, 1),
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--case", type=int, choices=range(12))
    p.add_argument("--lock", action="store_true")
    run(p.parse_args())
