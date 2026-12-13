"""Run unmodified Push-T Pro in separate processes and replay its action streams."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiments.transfer.design import SEEDS
from experiments.transfer.records import read, require, sha, write

from .design import (
    ARMS,
    COUNT,
    LOCK,
    NOTE,
    POLICY,
    SPLITS,
    STEPS,
    TRACES,
    TRAIN,
    configuration,
    key,
)

UPSTREAM = Path("research/jepa-dojo/jepa_dojo/pusht_pro")


def verify():
    locked = read(LOCK)
    locked.pop("utc")
    require(configuration() == locked, "Settings changed since registration")
    for path, digest in locked["weights"].items():
        require(sha(path) == digest, "Model mismatch " + path)
    for name, digest in locked["upstream"].items():
        require(sha(UPSTREAM / name) == digest, "Changed grader " + name)


def command(split, seed, arm, folder):
    options = f"{arm},{seed},{folder}/stream.bin"
    return [
        "-u",
        "-m",
        "jepa_dojo.pusht_pro.grade",
        "--policy",
        POLICY,
        "--policy-arg",
        options,
        "--split",
        split,
        "--tasks",
        str(COUNT),
        "--trained-on",
        TRAIN,
        "--note",
        NOTE,
        "--out",
        str(folder / "grade.jsonl"),
    ]


def stream(path):
    with path.open("rb") as f:

        def load():
            return np.load(f, allow_pickle=False)

        static = {
            k: load() for k in ("goal_digest", "goal", "geometry", "matrix", "fit", "start_digest")
        }
        rows = []
        size = path.stat().st_size
        while f.tell() < size:
            rows.append(load())
    result = dict(**static, records=np.stack(rows))
    validate(result)
    return result


def validate(result):
    v = result["records"]
    require(v.ndim == 3 and v.shape[1:] == (COUNT, 22) and 1 <= len(v) <= STEPS, "Invalid trace")
    require(all(np.isfinite(a).all() for a in result.values()), "Nonfinite trace")
    require(np.abs(v[:, :, 15:17]).max() <= 1.0, "Unbounded action")
    require(not v[:25, :, 21].any(), "Early recovery override")
    require(np.isin(v[:, :, 20:22], [0, 1]).all(), "Invalid control flag")
    for name, shape in dict(
        goal=(COUNT, 6),
        geometry=(COUNT, 11),
        matrix=(COUNT, 3, 3),
        fit=(COUNT,),
        goal_digest=(32,),
        start_digest=(32,),
    ).items():
        require(result[name].shape == shape, name)


def score_checks(score, split):
    require(score["task_set"] == SPLITS[split] and score["split"] == split, "Wrong tasks")
    require(score["tasks"] == COUNT and score["time_limit"] == STEPS, "Changed limits")
    require(not score["privileged"] and score["nonfinite_actions"] == 0, "Invalid evaluation")
    require(score["sim"].startswith("warp-") and not score["stopped_early"], "Incomplete run")
    require(
        score["policy"] == POLICY and score["trained_on"] == TRAIN and score["note"] == NOTE,
        "Declaration",
    )


def audit(folder, split, seed, arm):
    import torch
    from jepa_dojo.pusht_pro import grade, tasks

    require(Path(grade.__file__).resolve() == (UPSTREAM / "grade.py").resolve(), "Grader import")
    identifier = key(split, seed, arm)
    record = folder / "grade.jsonl"
    score = read(record)
    score_checks(score, split)
    require(score["policy_arg"] == f"{arm},{seed},{folder}/stream.bin", "Policy selection")
    receipt = read(folder / "run.json")
    require(receipt["lock"] == sha(LOCK) and receipt["key"] == identifier, "Receipt")
    require(receipt["command"] == command(split, seed, arm, folder), "Unexpected invocation")
    trace = folder / "trace.npz"
    if trace.exists():
        with np.load(trace, allow_pickle=False) as arrays:
            data = dict(arrays)
        validate(data)
    else:
        data = stream(folder / "stream.bin")
    actions = torch.tensor(data["records"][:, :, 15:17], device="cuda")
    problems, digest = grade.task_set(split, COUNT)
    require(digest == SPLITS[split], "Changed task digest")
    sim = grade.make_sim(COUNT, "cuda", "warp")
    pos = problems["start_pusher"].cuda()
    vel = torch.zeros_like(pos)
    pose = problems["start_block"].cuda()
    goal = problems["goal_block"].cuda()
    judge = tasks.Judge(goal)
    history = []
    for proposals in actions:
        executed = torch.where(judge.solved[:, None], 0.0, proposals)
        pos, vel, pose = sim.step(pos, vel, pose, executed)
        judge.update(pose)
        d, yaw = tasks.pose_error(pose, goal, judge.sim)
        history.append(torch.cat([executed, pos, vel, pose, d[:, None], yaw[:, None]], 1))
    states = torch.stack(history).cpu().numpy()
    at = judge.solved_at.cpu().numpy()
    require(len(states) == (int(at.max()) if (at > 0).all() else STEPS), "Episode length")
    new = grade.summarize(problems, judge, split, digest, COUNT, STEPS, None, 0.0)
    for field in ("solved", "ci95", "by_difficulty", "steps_to_solve_median", "tasks"):
        require(json.loads(json.dumps(new[field])) == score[field], field)
    if not trace.exists():
        with trace.open("xb") as f:
            np.savez_compressed(f, **data, states=states, at=at)
    else:
        require(
            np.array_equal(states, data["states"]) and np.array_equal(at, data["at"]),
            "Replay differs",
        )
    summary = dict(
        key=identifier,
        registry=sha(LOCK),
        grade=sha(record),
        trace=sha(trace),
        run=sha(folder / "run.json"),
        replayed=True,
        device=torch.cuda.get_device_name(),
        initial={name: data[name + "_digest"].tobytes().hex() for name in ("start", "goal")},
        steps=len(states),
        at=at.tolist(),
    )
    output = folder / "audit.json"
    if output.exists():
        saved = read(output)
        saved.pop("device")
        require(saved == {k: v for k, v in summary.items() if k != "device"}, "Audit disagrees")
    else:
        write(output, summary)
    print(
        identifier,
        "replayed",
        int((at > 0).sum()),
        "by 25",
        int(((at > 0) & (at <= 25)).sum()),
        "last step",
        len(states),
        flush=True,
    )


def study(root, replay):
    verify()
    for split in SPLITS:
        for seed in SEEDS:
            for arm in ARMS:
                tag = key(split, seed, arm)
                folder = root / tag
                if not replay and not folder.exists():
                    args = command(split, seed, arm, folder)
                    folder.mkdir(parents=True)
                    write(
                        folder / "run.json",
                        dict(
                            key=tag,
                            lock=sha(LOCK),
                            command=args,
                            began=datetime.now(timezone.utc).isoformat(),
                        ),
                    )
                    subprocess.run([sys.executable, *args], check=True)
                audit(folder, split, seed, arm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run", "replay"))
    parser.add_argument("--root", type=Path, default=TRACES)
    args = parser.parse_args()
    if args.mode == "register":
        require(not args.root.exists() and not LOCK.exists(), "Registration must precede scoring")
        write(LOCK, dict(utc=datetime.now(timezone.utc).isoformat(), **configuration()))
        print(sha(LOCK))
    else:
        study(args.root, args.mode == "replay")
