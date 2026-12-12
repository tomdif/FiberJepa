"""Run all paired systems or replay a recorded archive using the Pro CUDA setup."""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.transfer.design import METHODS, SEEDS, Body, Camera, attainment
from experiments.transfer.planners import Controller
from experiments.transfer.records import digest, read, require, sha, write
from experiments.transfer.run import now, replay, runtime, simulate, verify_sources
from experiments.transfer.scene import Renderer, Simulator

from .design import (
    COUNT,
    DESIGN,
    GROUPS,
    LOCK,
    MODES,
    PARENT,
    TABLE,
    TRACES,
    cell,
    errors,
    export,
    generate,
    index,
    load,
)
from .rectify import Board


def verify():
    parent = read(PARENT)
    parent.pop("utc")
    require(parent == verify_sources(), "Original models, program or simulator changed")
    return index()


def register():
    require(not LOCK.exists() and not TRACES.exists(), "Already registered or scored")
    if not TABLE.exists() and not DESIGN.exists():
        export()
    settings, cases = generate()
    s, t = load()
    require(s == settings and np.array_equal(t, cases), "Could not restore sample")
    write(LOCK, dict(utc=now(), **verify()))
    print("Registered", sha(LOCK), flush=True)


class Inputs:
    """Adapt RGB frames in front of the same existing controller.

    The shared simulator driver sees the underlying controller's state for logging.
    It supplies only images to reset and act.
    """

    def __init__(self, policy, mode, rng):
        require(mode in MODES, "Unknown image mapping")
        self.policy = policy
        self.mode = mode
        self.rng = rng

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self, goal):
        torch.manual_seed(self.rng)
        self.mapping = Board(goal) if self.mode == "rectified" else None
        adjusted = self.mapping(goal) if self.mapping is not None else goal
        self.fingerprints = {"goal": digest(adjusted)}
        self.policy.reset(adjusted)

    def act(self, images):
        adjusted = self.mapping(images) if self.mapping is not None else images
        if self.policy.tick == 0:
            self.fingerprints["start"] = digest(adjusted)
        return self.policy.act(adjusted)

    def collect(self, record):
        if self.mapping is not None:
            record["matrix"] = self.mapping.matrices
            record["estimated"] = self.mapping.ok
            self.fingerprints["matrix"] = hashlib.sha256(record["matrix"].tobytes()).hexdigest()
            self.fingerprints["fallback"] = int((~record["estimated"]).sum())
        return self.fingerprints


def score(tasks, body, record):
    entry, hit = attainment(*errors(tasks, body, record["pose"]))
    return dict(first=entry.tolist(), hold=hit.tolist(), solved=int((hit > 0).sum()))


def verified(folder, tasks, body):
    row = read(folder / "receipt.json")
    data = folder / "trajectory.npz"
    require(row["key"] == folder.name and row["registry"] == sha(LOCK), "Different trial or lock")
    require(row["trajectory"] == sha(data) and row["replay"] is True, "Changed trial")
    with np.load(data, allow_pickle=False) as z:
        record = dict(z)
    require(score(tasks, body, record) == row["outcome"], "Grade mismatch")
    return row, record


def check_pair(j, mode, row, shared, processed):
    before = shared.setdefault(j, row["raw"])
    after = processed.setdefault((j, mode), row["processed"])
    require(before == row["raw"] and after == row["processed"], "Unmatched inputs or random stream")
    if mode == "raw":
        require({k: before[k] for k in ("start", "goal")} == after, "Raw preprocessing changed")


@torch.no_grad()
def study(root, command, device):
    frozen = read(LOCK)
    frozen.pop("utc")
    require(frozen == verify(), "Code or input changed after registration")
    settings, cases = load()
    root.mkdir(parents=True, exist_ok=True)
    shared, processed = {}, {}
    start = time.monotonic()
    for seed in SEEDS:
        for method in METHODS:
            policy = None
            for j, (s, tasks) in enumerate(zip(settings, cases, strict=True)):
                body = Body(**s["body"])
                sim = Simulator(body, COUNT, device)
                eye = None
                for mode in MODES:
                    tag = cell(j, mode, method, seed)
                    folder = root / tag
                    if folder.exists() or command == "replay":
                        row, recorded = verified(folder, tasks, body)
                        check_pair(j, mode, row, shared, processed)
                        if command == "replay":
                            replay(sim, tasks, recorded)
                            print("Replayed", tag, flush=True)
                        continue
                    if policy is None:
                        policy = Controller(COUNT, device, f"models/pro_{seed}.pt", method)
                    if eye is None:
                        eye = Renderer(body, Camera(**s["camera"]), device)
                    adapted = Inputs(policy, mode, s["rng"])
                    begin = now()
                    identity, record = simulate(sim, eye, adapted, tasks)
                    fingerprints = adapted.collect(record)
                    replay(sim, tasks, record)
                    with TemporaryDirectory(dir=root) as tmp:
                        staging = Path(tmp)
                        target = staging / "trajectory.npz"
                        np.savez_compressed(target, **record)
                        row = dict(
                            key=tag,
                            registry=sha(LOCK),
                            trajectory=sha(target),
                            begin=begin,
                            finish=now(),
                            raw=identity,
                            processed=fingerprints,
                            runtime=runtime(),
                            replay=True,
                            outcome=score(tasks, body, record),
                        )
                        check_pair(j, mode, row, shared, processed)
                        write(staging / "receipt.json", row)
                        os.rename(staging, folder)
                    print(
                        "Recorded and replayed",
                        tag,
                        "seconds",
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
                    del adapted
            del policy
            torch.cuda.empty_cache()
    require(len(shared) == GROUPS and len(processed) == GROUPS * len(MODES), "Missing pair")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["lock", "run", "replay"])
    parser.add_argument("--root", type=Path, default=TRACES)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Keep assertions enabled")
    if args.command == "lock":
        register()
    else:
        study(args.root, args.command, torch.device("cuda"))
