import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber.evaluate import save_result
from fiber.multi.bench import LIMIT, NAMES, close, make, seed_for, trial
from fiber.multi.policy import ObjectFiber


def run(
    count,
    seed,
    split,
    episodes,
    tasks,
    mode,
    rounds,
    tag,
    keep,
    limit=None,
    debug=False,
    offset=0,
    blind=False,
    strategy="base",
):
    if split == "paper":
        assert (
            episodes == 50
            and tasks == list(range(1, 6))
            and limit is None
            and not offset
            and not debug
        )
    visual = None
    if blind:
        from fiber.multi.blind import Observer

        visual = Observer(count, seed)
    use = make
    if count in (4, 8):
        assert not blind
        from fiber.multi.large import make as use
        from fiber.multi.scene import large_policy

        if strategy == "base":
            p = large_policy(count, seed, mode, rounds)
        elif strategy == "evidence":
            from fiber.multi.evidence import EvidenceFiber

            p = EvidenceFiber(count, seed, mode, rounds)
        elif strategy == "clearance":
            from fiber.multi.clearance import ClearanceFiber

            p = ClearanceFiber(count, seed, mode, rounds, strategy)
        else:
            from fiber.multi.memory import TrackedFiber

            p = TrackedFiber(count, seed, mode, rounds, strategy)
    else:
        assert strategy == "base"
        p = ObjectFiber(count, seed, mode, rounds, visual)
    if visual is not None:
        p.meta.update(visual.meta)
        p.meta["parameters"] += visual.meta["arm_parameters"]
    t = time.monotonic()
    rows = []
    folder = Path("results/multi") / NAMES[count]
    out = folder / f"{tag}_s{seed}_{split}.json"
    print(out, flush=True)

    def inspect(i, frame, state, a, policy):
        u = state[12:19].copy()
        v = state[19:].reshape(count, 9)[:, :3]
        print(
            i,
            policy.stage,
            policy.block,
            u.round(3),
            a.round(3),
            v[policy.block].round(3),
            flush=True,
        )
        if policy.duration == 1 and policy.stage == "align":
            print(
                "scan",
                policy.x.round(4),
                policy.std.round(2),
                policy.layer.round(2),
                policy.log[-1],
            )
            cv2.imwrite(f"scratch/multi_{count}_{task}_{idx}_{i}.png", frame.image[:, :, ::-1])

    fresh = split in ("paper", "check", "study")
    journal = out.with_suffix(".jsonl")
    folder.mkdir(parents=True, exist_ok=True)
    if fresh:
        files = ["fiber/multi/" + n + ".py" for n in ["bench", "vision", "policy", "grip"]]
        if count in (4, 8):
            files += ["fiber/multi/large.py", "fiber/multi/scene.py"]
        if strategy != "base":
            files += ["fiber/multi/memory.py"]
        if strategy == "evidence":
            files += ["fiber/multi/evidence.py"]
        if strategy in ("clearance", "evidence"):
            files += ["fiber/multi/clearance.py"]
        if blind:
            files += ["fiber/multi/blind.py", "fiber/multi/arm.py"]
        src = {k: hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files}
        p.meta["source_hashes"] = src
        header = dict(
            policy=p.meta, episodes=episodes, tasks=tasks, keep=keep, limit=limit, offset=offset
        )
        if journal.exists():
            cache = [json.loads(r) for r in journal.read_text().splitlines()]
            assert cache[0] == header
            rows = cache[1:]
        else:
            with journal.open("x") as f:
                f.write(json.dumps(header) + "\n")
        done = {v["seed"]: v for v in rows}
    env = None if fresh else use(count)
    try:
        for task in tasks:
            solved = 0
            for idx in range(offset, offset + episodes):
                s = seed_for(split, task, idx)
                if fresh:
                    if s in done:
                        solved += int(done[s]["success"])
                        continue
                    env = use(count, s)
                row = trial(p, env, s, task, count, blind, limit, keep, inspect if debug else None)
                if fresh:
                    close(env)
                    env = None
                row["index"] = idx
                row["grasp_misses"] = p.grasp_misses
                row["moves"] = p.log
                solved += int(row["success"])
                rows.append(row)
                if fresh:
                    with journal.open("a") as stream:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                if idx % 5 == 4 or idx == offset + episodes - 1 or not row["success"]:
                    print(
                        "task",
                        task,
                        idx + 1 - offset,
                        solved,
                        "steps",
                        row["steps"],
                        "moves",
                        p.scans,
                        "missed",
                        p.grasp_misses,
                        round(time.monotonic() - t, 1),
                        flush=True,
                    )
        assert len(rows) == episodes * len(tasks)
        scores = [sum(int(r["success"]) for r in rows if r["task_id"] == k) for k in tasks]
        elapsed = time.monotonic() - t
        summary = dict(
            task=NAMES[count],
            split=split,
            budget=limit or LIMIT[count],
            seed=seed,
            episodes=episodes,
            tasks=tasks,
            fresh=fresh,
            n=len(rows),
            offset=offset,
            success=100 * sum(scores) / len(rows),
            successes=sum(scores),
            per_task=scores,
            mean_actions=float(np.mean([r["steps"] for r in rows])),
            elapsed=elapsed,
            observations="RGB" if blind else "RGB + arm19 + goal xyz",
        )
        print(summary, flush=True)
        save_result(out, dict(**summary, policy=p.meta, outcomes=rows))
    finally:
        if env is not None:
            close(env)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, nargs="+", default=[2, 3])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(1, 6)))
    p.add_argument("--split", choices=["dev", "paper", "check", "study"], default="dev")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--mode", choices=["fiber", "linear"], default="fiber")
    p.add_argument(
        "--strategy",
        choices=["base", "memory", "order", "both", "clearance", "evidence"],
        default="base",
    )
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--tag", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--keep", action="store_true")
    p.add_argument("--blind", action="store_true")
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    for count in a.count:
        for seed in a.seeds:
            run(count, seed, **{k: v for k, v in vars(a).items() if k not in ("count", "seeds")})
