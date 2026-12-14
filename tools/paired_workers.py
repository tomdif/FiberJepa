"""Connect two trusted trainer subprocesses, e.g. over authenticated SSH sessions.

Each command is a JSON array of argv strings, with no shell interpolation by
this launcher. Use separate working directories. Do not put passwords or other
secrets in command line arguments. Do not connect an untrusted peer.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait


def argv(value):
    cmd = json.loads(value)
    if not (isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd) and cmd[0]):
        raise ValueError("Expected an argument array")
    return cmd


def relay(source, target):
    sent = 0
    with target:
        while data := source.read1(1 << 16):
            target.write(data)
            target.flush()
            sent += len(data)
    return sent


def connect(left, right, timeout=900):
    if timeout <= 0:
        raise ValueError("Use a positive timeout")
    start = time.monotonic()
    workers = []
    with ThreadPoolExecutor(max_workers=2) as pool, contextlib.ExitStack() as stack:
        try:
            for cmd in (left, right):
                workers.append(
                    stack.enter_context(
                        subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                    )
                )
            p, q = workers
            futures = [pool.submit(relay, a.stdout, b.stdin) for a, b in ((p, q), (q, p))]
            done, pending = wait(futures, timeout=timeout, return_when=FIRST_EXCEPTION)
            for item in done:
                item.result()
            if pending:
                raise TimeoutError("Training pair timed out")
            status = [w.wait(timeout=max(0, start + timeout - time.monotonic())) for w in workers]
            if any(status):
                raise RuntimeError(f"Training processes exited with {status}")
            sizes = [task.result() for task in futures]
            if not sizes[0] or sizes[0] != sizes[1]:
                raise ValueError("Unequal traffic")
            return sizes
        finally:
            for w in workers:
                if w.poll() is None:
                    w.kill()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left", required=True, type=argv)
    p.add_argument("--right", required=True, type=argv)
    p.add_argument("--timeout", type=float, default=900)
    args = p.parse_args()
    print(json.dumps(dict(bytes_per_direction=connect(args.left, args.right, args.timeout))))
