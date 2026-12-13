"""Test alternative pacing rules in the published Cube evaluator."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .control import RULES, Pace
from .panel import data, identity

OUT = Path("results/stride")
FITS = (0, 42, 3072)
SIZE = 5


def batch_eval(swm, policy, raw, start, cfg):
    from scripts.native_h import Adapter

    end = start + SIZE
    chunk = {
        **raw,
        "data": [dict(e) for e in raw["data"][start:end]],
        "episodes_idx": raw["episodes_idx"][start:end],
        "start_steps": raw["start_steps"][start:end],
    }
    ev = cfg["eval"]
    kw = {**cfg["world"], "num_envs": SIZE, "max_episode_steps": 2 * ev["eval_budget"]}
    if ev["eval_budget"] != 30 or ev["goal_offset_steps"] != 20:
        raise ValueError("Different task settings")
    world = swm.World(**kw, image_shape=(ev["img_size"],) * 2)
    try:
        adapter = Adapter(policy, "cube", world)
        world.set_policy(adapter)
        v = world.evaluate_from_dataset(
            None,
            episodes_idx=None,
            start_steps=None,
            goal_offset_steps=20,
            eval_budget=30,
            callables=ev["callables"],
            load_eval_trajs_path=chunk,
            start_state_mode=ev.get("start_state_mode", "dataset_full"),
            goal_state_mode=ev.get("goal_state_mode", "dataset_full"),
        )
        first = np.nan_to_num(v["steps_to_success"]).astype(int)
        if not np.array_equal(first > 0, v["episode_successes"]):
            raise ValueError("Inconsistent first hit")
        return first, adapter.acts
    finally:
        for env in world.envs.unwrapped.envs:
            u = env.unwrapped
            if getattr(u, "_renderer", None) is not None:
                u._renderer.close()
                u._renderer = None
        world.close()


@torch.no_grad()
def run(split, rules, seeds, device="cuda", out=OUT):
    import stable_worldmodel as swm

    from fiber.hbench import REPO
    from scripts.run_hjepa import build_policy

    torch.set_num_threads(2)
    if (REPO / "stable_worldmodel").resolve() != Path(swm.__file__).resolve().parent:
        raise ValueError("Use the pinned Stable WorldModel fork")
    cfg = yaml.safe_load((REPO / "h_jepa/config/eval/cube_flat.yaml").read_text())
    raw = data(split)
    rows = identity(raw)
    dest = out / split
    dest.mkdir(exist_ok=True, parents=True)
    sources = [Path(__file__).with_name(f"{name}.py") for name in ("trial", "control", "panel")]
    sources.extend(map(Path, ["scripts/native_h.py", "fiber/neural.py", "scripts/run_hjepa.py"]))
    source = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    n = len(rows)
    if n % SIZE:
        raise ValueError("Use complete batches")
    start = time.monotonic()
    for seed in seeds:
        base = build_policy("cube", seed, device)
        for name in rules:
            path = dest / f"{name}_{seed}.npz"
            if path.exists():
                continue
            policy = Pace(base, name)
            np.random.seed(seed)
            torch.manual_seed(seed)
            results = []
            for i in range(0, n, SIZE):
                results.append(batch_eval(swm, policy, raw, i, cfg))
            hits, actions = (np.concatenate(items) for items in zip(*results, strict=True))
            meta = dict(
                split=split,
                seed=seed,
                rule=name,
                model=base.meta["ckpt"],
                n=n,
                rows=rows,
                source=source,
            )
            temporary = path.with_suffix(".partial")
            with temporary.open("xb") as f:
                np.savez_compressed(
                    f,
                    first=hits,
                    actions=actions,
                    record=np.frombuffer(
                        json.dumps(meta, sort_keys=True, allow_nan=False).encode(), np.uint8
                    ),
                )
            temporary.replace(path)
            print(
                "Pace",
                name,
                seed,
                *[int(((hits > 0) & (hits <= h)).sum()) for h in (10, 15, 20, 25, 30)],
                round(float(np.where(hits, hits, 30).mean()), 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=["dev", "public", "reserve"])
    cli.add_argument("--rules", choices=RULES, nargs="+", default=list(RULES))
    cli.add_argument("--seeds", choices=FITS, nargs="+", type=int, default=[0])
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--out", type=Path, default=OUT)
    run(**vars(cli.parse_args()))
