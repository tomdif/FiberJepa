"""A separate, application-like screen with self-declared completion.

This is never an OGBench score. The evaluator hides terminal success and
measures the scene after withdrawal and a settling period. It never
communicates current block coordinates, rewards or outcome to the policy.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import gymnasium as gym
import numpy as np
import torch

from fiber.evaluate import save_result, sha
from fiber.multi.bench import LIMIT, Frame, close, nc
from fiber.multi.evidence import EvidenceFiber
from fiber.multi.large import make, register
from fiber.multi.policy import metric
from fiber.multi.scene import large_policy

CONDITIONS = ["clean", "drift", "light", "lag", "combined"]


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def sensor(image, condition, direction):
    if condition in ("light", "combined"):
        gain = np.array([1.08, 0.98, 0.88]) if direction > 0 else np.array([0.90, 1.01, 1.08])
        image = np.clip(np.rint(image * gain), 0, 255).astype(np.uint8)
    if condition in ("drift", "combined"):
        mat = np.array([[1.0, 0.0, 2.0 * direction], [0.0, 1.0, -direction]])
        image = cv2.warpAffine(image, mat, (224, 224), borderMode=cv2.BORDER_REPLICATE)
    return image


class Completion:
    """Monitor only estimated scene tokens after release and withdrawal."""

    def __init__(self, policy, threshold=0.021):
        self.policy = policy
        self.threshold = threshold

    def reset(self):
        self.policy.reset()
        self.scans = []
        self.think_ns = []
        self.request = False

    def __call__(self, frame):
        p = self.policy
        scan = p.scans
        t = time.perf_counter_ns()
        action = p(frame)
        self.think_ns.append(time.perf_counter_ns() - t)
        if p.scans > scan:
            err = np.linalg.norm(p.x - p.goal, axis=1)
            self.scans.append(
                dict(
                    at=p.i - 1,
                    source=p.x.tolist(),
                    max_gap_mm=float(1000 * err.max()),
                    low_confidence=int((p.layer[:, -1] > 0.65).sum()),
                )
            )
            self.request = bool(np.all(err < self.threshold))
            if self.request:
                # The controller requested completion before executing the next move.
                return np.zeros(5, np.float32)
        return np.asarray(action, np.float32)


def trial(w, seed, task, count, condition, keep=False, variant="base"):
    rng = np.random.default_rng([118, seed])
    sign = int(rng.choice([-1, 1]))
    sample = gym.spaces.Box.sample

    def settled(box, *args, **kw):
        box.seed(int(rng.integers(2**31)))
        return sample(box, *args, **kw)

    # Common settling actions make pairing the experiment possible.
    with patch.object(gym.spaces.Box, "sample", settled):
        outer = make(count, seed)
    try:
        env = outer.unwrapped
        env._terminate_at_goal = False
        with patch.object(gym.spaces.Box, "sample", settled):
            ob, info = env.reset(seed=seed, options={"task_id": task, "render_goal": True})
        initial = digest(ob)
        target = nc.goal_xyz(info["goal"].astype(np.float32)).reshape(count, 3)
        goal = sensor(info["goal_rendered"].copy(), condition, sign)
        goal_hash = digest(target)
        # Private references. Scoring and recording only.
        reference = env._data.mocap_pos[env._cube_target_mocap_ids].copy()
        w.reset()
        first, at, hold = 0, 0, 20
        prev = np.zeros(5, np.float32)
        measured = []
        all_actions = []
        scan_errors = []
        sim_steps = 0
        im = goal
        n = LIMIT[count]
        for i in range(n):
            if not at and i < n - hold:
                obs = ob[:19].astype(np.float32)
                # Only the observation stage uses the camera. At all other
                # phases the controller reads proprioception exclusively.
                if w.policy.stage == "observe":
                    im = sensor(env.render(camera="front_pixels"), condition, sign)
                k = len(w.scans)
                a = w(Frame(im, goal, obs, target))
                if len(w.scans) > k:
                    source = metric(ob[19:].reshape(count, 9)[:, :3])
                    error = np.linalg.norm(source - np.array(w.scans[-1]["source"]), axis=1) * 1000
                    scan_errors.append(error.tolist())
                if w.request:
                    at = i + 1
            else:
                a = np.zeros(5, np.float32)
            if not np.isfinite(a).all() or a.shape != (5,):
                raise ValueError("bad action")
            command = np.clip(a, -1, 1).astype(np.float32)
            issued = prev if condition in ("lag", "combined") else command
            prev = command
            all_actions.append(issued)
            ob, _, term, trunc, info = env.step(issued)
            if term or trunc:
                raise RuntimeError("unexpected termination of diagnostic")
            if not first and info["success"]:
                first = i + 1
            delta = 1000 * np.linalg.norm(
                metric(ob[19:].reshape(count, 9)[:, :3]) - reference, axis=1
            )
            measured.append((float(delta.max()), float(ob[14] / 10), float(ob[17])))
            sim_steps = i + 1
            if at and sim_steps >= at + hold - 1:
                break
        gap, height, jaw = np.array(measured[-10:]).T
        stable = bool(height.min() >= 0.180 and jaw.max() <= 0.20)
        worst = float(gap.max())

        def ok(mm):
            return bool(at and stable and worst <= mm)

        counts = np.asarray(scan_errors)
        actions = np.stack(all_actions)
        record = dict(
            seed=seed,
            task=task,
            direction=sign,
            condition=condition,
            initial=initial,
            goal=goal_hash,
            requested=at,
            first_hit=first,
            hit=bool(first),
            steps=sim_steps,
            withdrawn=stable,
            gap_max_mm=worst,
            pass10=ok(10),
            pass20=ok(20),
            pass40=ok(40),
            false10=bool(at and not ok(10)),
            images=len(w.scans),
            grasp_misses=w.policy.grasp_misses,
            worst_scan_mm=float(counts.max()) if counts.size else None,
            actions_sha=digest(actions),
            time_ns=sum(w.think_ns),
        )
        if getattr(w.policy, "fit", None) is not None:
            err, dx, dy, gain = w.policy.fit
            record.update(
                dx=dx, dy=dy, gain=gain.tolist(), calibration_error=err, delayed=w.policy.delayed
            )
        if first:
            record.update(
                first_gap_mm=measured[first - 1][0],
                first_hand_z=measured[first - 1][1],
                first_jaw=measured[first - 1][2],
            )
        if keep:
            record.update(scans=w.scans, error_mm=scan_errors, actions=actions.tolist())
        return record
    finally:
        close(outer)


def stats(rows):
    totals = {
        k: sum(int(bool(r[k])) for r in rows)
        for k in ["hit", "requested", "withdrawn", "pass10", "pass20", "pass40", "false10"]
    }
    totals.update(
        steps=round(float(np.mean([r["steps"] for r in rows])), 2),
        missed_grasps=sum(r["grasp_misses"] for r in rows),
    )
    return totals


def run(count, conditions, mode, episodes, seed, offset, split, keep, tag, adapt, threshold):
    register()
    out = Path("results/fixture") / split
    out.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    if count == 4:
        policy = large_policy(count, seed, mode, 3)
    else:
        policy = EvidenceFiber(count, seed, mode)
    if adapt:
        from fiber.multi.calibration import Adapted

        policy = Adapted(policy)
    w = Completion(policy, threshold)
    for condition in conditions:
        file = out / f"{tag}_{count}_{mode}_{seed}_{condition}.json"
        if file.exists():
            continue
        rows = []
        for task in range(1, 6):
            for idx in range(offset, offset + episodes):
                s = dict(dev=370000000, check=470000000)[split] + task * 100000 + idx
                rows.append(trial(w, s, task, count, condition, keep))
            print(
                condition,
                mode,
                task,
                len(rows),
                stats(rows),
                round(time.monotonic() - t, 1),
                flush=True,
            )
        save_result(
            file,
            dict(
                split=split,
                condition=condition,
                count=count,
                mode=mode,
                n=len(rows),
                seed=seed,
                policy=policy.meta,
                source=sha(__file__),
                threshold=threshold,
                adapt=adapt,
                summary=stats(rows),
                outcomes=rows,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, choices=[4, 8], default=4)
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    p.add_argument("--mode", choices=["fiber", "linear"], default="fiber")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", choices=["dev", "check"], default="dev")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--tag", default="v1")
    p.add_argument("--adapt", action="store_true")
    p.add_argument("--threshold", type=float, default=0.021)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(**vars(p.parse_args()))
