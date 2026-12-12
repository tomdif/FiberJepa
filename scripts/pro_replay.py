"""After scoring only, replay the grade-process action trace. No planner imports this module."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from jepa_dojo.pusht_pro import grade
from jepa_dojo.pusht_pro import tasks as T

from fiber.evaluate import sha


def audit(root, split, device="cuda", partial=False, proposal=False):
    if proposal and split != "dev":
        raise ValueError("Proposal studies use only development data.")
    src = Path("results/pro") / split / root
    trace = src.with_name(root + "_sensors.npz")
    out = src.with_name(root + "_audit.json")
    if partial:
        assert split == "dev"
    with np.load(trace) as block:
        v = block["records"]
        g = block["goal"]
    states = torch.tensor(v, device=device)
    actions = states[:, :, 15:17].contiguous()
    assert v.ndim == 3 and v.shape[2] == 21 and np.isfinite(v).all()
    assert g.shape == (v.shape[1], 6)
    n = states.shape[1]
    tasks, sig = grade.task_set(split, n)
    if not partial:
        lines = src.with_suffix(".jsonl").read_text().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert n == 500 and not record["privileged"] and record["nonfinite_actions"] == 0
        assert record["sim"].startswith("warp-") and not record["stopped_early"]
        assert (
            record["tasks"] == n
            and record["split"] == split
            and record["task_set"] == sig == grade.DIGESTS[split]
        )
        assert record["time_limit"] == 300 and record["policy"] == (
            "experiments.pro_policy" if proposal else "fiber.pro.policy"
        )
    sim = grade.make_sim(n, device, "warp")
    pos = tasks["start_pusher"].to(device)
    vel = torch.zeros_like(pos)
    pose = tasks["start_block"].to(device)
    goal = tasks["goal_block"].to(device)
    judge = T.Judge(goal)
    truth = []
    for a in actions:
        d, angle = T.pose_error(pose, goal, judge.sim)
        truth.append(torch.stack([d * 224 / 512, angle], 1))
        a = torch.where(judge.solved[:, None], 0.0, a)
        pos, vel, pose = sim.step(pos, vel, pose, a)
        judge.update(pose)
    at = judge.solved_at.cpu().numpy()
    valid = judge.solved.cpu().numpy()
    misses = np.where(~valid)[0]
    errors = torch.stack(truth).cpu().numpy()
    errors[:, :, 1] *= 180 / np.pi
    estimate = v[:, :, 17:19].copy()
    estimate[:, :, 1] *= 180 / np.pi
    mask = np.arange(len(v))[:, None] < np.where(valid, at, 300)
    q = np.percentile(np.abs(errors - estimate)[mask], [50, 95, 99, 99.9, 100], axis=0)
    reject = np.any(
        (estimate[:, :, 0] < 8.25)
        & (estimate[:, :, 1] < 0.33 * 180 / np.pi)
        & ((errors[:, :, 0] > 8.75) | (errors[:, :, 1] > 20.0))
        & mask,
        axis=0,
    )
    print(
        "replay",
        int(valid.sum()),
        "of",
        n,
        "trace",
        len(v),
        "steps",
        np.percentile(at[valid], [0, 25, 50, 75, 90, 95, 99, 100]) if valid.any() else None,
        "false stops",
        int(reject.sum()),
    )
    print("absolute errors, camera px and degrees", q.round(3))
    print(
        "unresolved estimated and actual residual",
        [
            (int(i), estimate[-1, i].round(3).tolist(), errors[-1, i].round(3).tolist())
            for i in misses[:10]
        ],
    )
    if not partial:
        graded = grade.summarize(tasks, judge, split, sig, n, 300, None, 0.0)
        for k in ["tasks", "solved", "ci95", "steps_to_solve_median", "by_difficulty"]:
            assert json.loads(json.dumps(graded[k])) == record[k], (k, graded[k], record[k])
        assert len(v) == (int(at.max()) if valid.all() else 300)
        print("matches grader and difficulty groups")
        data = dict(
            result_sha=sha(src.with_suffix(".jsonl")),
            trace_sha=sha(trace),
            action_steps=len(v),
            score=record,
            at=at.tolist(),
            redone=True,
            false_stops=np.flatnonzero(reject).tolist(),
            errors=q.tolist(),
            misses=misses.tolist(),
            by_deadline={
                str(t): int(((at <= t) & valid).sum())
                for t in [20, 25, 30, 40, 50, 60, 100, 200, 300]
            },
        )
        out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--proposal", action="store_true", help="Replay a development proposal control")
    torch.set_num_threads(2)
    audit(**vars(p.parse_args()))
