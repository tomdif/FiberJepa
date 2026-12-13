"""Register or run the public radio pilot. Use the separate policy environment.

The simulator needs its own interpreter and a user-installed dataset under
the upstream terms. Only the official evaluator runs in that environment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

BASE = Path("benchmarks/behavior")
LOCK = BASE / "public-lock.json"
TASK = "turning_on_radio"
COMMIT = "cd28eb2f978d3120c9ef8fd6ec0d4e3b25741def"
ORDERS = ("fiber_a", "fiber_b", "linear_a", "direct_b", "direct_a", "linear_b")
PARTS = {"a": list(range(5)), "b": list(range(5, 10))}
TRACK = "omnigibson.eval.wrappers.RGBDFullResWrapper"
CHUNK = 6
FILES = [
    "__init__",
    "policy",
    "motion",
    "geometry",
    "perception",
    "response",
    "forecast",
    "server",
    "table",
    "stance",
    "public",
]
POLICY = {"numpy": "2.2.6", "scipy": "1.15.3", "msgpack": "1.2.4", "websockets": "15.0.1"}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def require(value, message):
    if not value:
        raise ValueError(message)


def write(path, info):
    with path.open("x") as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write("\n")


def declaration():
    files = [Path("experiments/behavior") / f"{f}.py" for f in FILES]
    files.extend(
        BASE / f
        for f in ("public-protocol.md", "reach.csv", "tilted.csv", "relaxed.csv", "radio.json")
    )
    weights = json.loads(Path("benchmarks/artifacts/radio-models.json").read_text())
    return dict(
        task=TASK,
        upstream=COMMIT,
        mode="public_test",
        track=TRACK,
        groups=PARTS,
        chunk=CHUNK,
        order=list(ORDERS),
        rollouts=1,
        override_max_steps=False,
        policy=POLICY,
        files={str(f): digest(f) for f in files},
        models={
            k: v["sha256"] for k, v in weights["files"].items() if not k.endswith("errors.json")
        },
    )


def verify(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    require(
        git("rev-parse", "HEAD") == COMMIT
        and git("status", "--porcelain", "--untracked-files=no") == "",
        "Use the unmodified registered evaluation revision",
    )
    base = repo / "OmniGibson/omnigibson/eval"
    files = [p for p in base.rglob("*") if p.is_file() and p.suffix in (".py", ".yaml")]
    result = {str(f.relative_to(repo)): digest(f) for f in sorted(files)}
    require(len(result) >= 8, "Evaluator installation")
    for name, version in POLICY.items():
        require(importlib.metadata.version(name) == version, f"Policy version {name}")
    for k, h in declaration()["models"].items():
        require(digest(k) == h, "Weights")
    return result


def check(repo):
    locked = json.loads(LOCK.read_text())
    require(locked["design"] == declaration(), "Protocol changed")
    require(locked["evaluator"] == verify(repo), "Changed evaluation sources")


def arguments(key, port):
    variant, part = key.split("_")
    ids = PARTS[part]
    server = ["-u", "-m", "experiments.behavior.server", "--planner", variant, "--port", str(port)]
    runner = [
        "-u",
        "-m",
        "omnigibson.eval.eval",
        "--mode",
        "public_test",
        "--task-name",
        TASK,
        "--num-envs",
        str(len(ids)),
        "--instance-indices",
        *map(str, ids),
        "--num-rollouts",
        "1",
        "--policy",
        "websocket",
        "--port",
        str(port),
        "--replay-action-chunk-size",
        str(CHUNK),
        "--headless",
        "--env-wrapper",
        TRACK,
    ]
    return server, runner


def run(key, repo, sim, root, port):
    folder = root / key
    if folder.exists():
        done = folder / "complete.json"
        require(done.exists(), f"Review interrupted run {key}. Existing cases must be retained.")
        receipt = json.loads(done.read_text())
        require(receipt["lock"] == digest(LOCK), "Different study")
        for name, h in receipt["files"].items():
            require(digest(folder / name) == h, "Evidence changed")
        print(key, "complete")
        return
    folder.mkdir(exist_ok=False, parents=True)
    client, runner = arguments(key, port)
    print(now(), key, "starting", flush=True)
    write(
        folder / "invocation.json",
        dict(key=key, lock=digest(LOCK), utc=now(), policy=client, evaluator=runner),
    )
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    audit = folder / "proposals.jsonl"
    with (folder / "policy.log").open("xb") as out:
        process = subprocess.Popen(
            [sys.executable, *client, "--audit", str(audit)],
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(120):
                require(process.poll() is None, "Policy server exited before evaluation")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as response:
                        if response.status == 200 and audit.exists():
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("Policy server is unavailable")
            # Keep the venv interpreter path intact. Resolving its symlink
            # would launch the system interpreter without OmniGibson.
            with (folder / "simulation.log").open("xb") as stream:
                subprocess.run(
                    [
                        str(sim.absolute()),
                        *runner,
                        "--output-dir",
                        str((folder / "scores").absolute()),
                    ],
                    cwd=repo,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    scores = sorted((folder / "scores/json").glob("*.json"))
    expected = [301 + i for i in PARTS[key.split("_")[1]]]
    require(
        [json.loads(path.read_text())["instance_id"] for path in scores] == expected,
        "Missing records",
    )
    files = [folder / "invocation.json", audit, *scores]
    write(
        folder / "complete.json",
        dict(
            key=key,
            utc=now(),
            lock=digest(LOCK),
            files={str(f.relative_to(folder)): digest(f) for f in files},
        ),
    )
    print(now(), key, "recorded", len(scores), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["register", "verify", "run"])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--sim", type=Path)
    parser.add_argument("--root", type=Path, default=Path("results/behavior-public"))
    parser.add_argument("--port", type=int, default=8124)
    args = parser.parse_args()
    if args.mode == "register":
        require(not args.root.exists() and not LOCK.exists(), "Register before the test")
        write(LOCK, dict(utc=now(), design=declaration(), evaluator=verify(args.repo)))
    check(args.repo)
    print("Verified registration", digest(LOCK), flush=True)
    if args.mode == "run":
        require(args.sim and args.sim.is_file(), "Provide the simulator Python interpreter")
        for key in ORDERS:
            check(args.repo)
            run(key, args.repo, args.sim, args.root, args.port)


if __name__ == "__main__":
    main()
