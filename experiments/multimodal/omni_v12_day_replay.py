"""Diagnose all common-input failures with identical open-loop command tapes.

The archived rejection always stands. No result from this run replaces a
missing score. Only actuator commands and RGB enter this instrumentation.
"""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from . import omni_v12_day_control as run
from .omni_v12_cache import file_digest, save_json

f = run.f
OUT = run.OUT.parent / "day_replay"
FITS = (3072, 3073, 3074)


def distance(a, b):
    d = np.abs(a.astype(np.int16) - b)
    return dict(maximum=int(d.max()), mae=float(d.mean()), pixels=int((d > 1).any(-1).sum()))


def repeat(env, db, i, j, tape, images):
    assert run.fork.execute(env, db, i, j, []) == 0
    frames = []
    hit = 0
    for n, cmd in enumerate(tape, 1):
        _, _, done, trunc, _ = env.step(np.asarray(cmd, dtype=np.float64))
        assert not trunc
        if done:
            hit = n
            break
        if n % 3 == 0 and n < len(tape):
            x = env.render().copy()
            y = env.render().copy()
            if n not in images:
                images[n] = x.copy()
            frames.append(dict(t=n, sha=f.sha(x), reset=distance(x, images[n]), again=distance(x, y)))
    return dict(first=hit, rows=frames)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    f.seed(8435)
    _, _, manifests, protocols, runner = run.bench.libraries()
    OUT.mkdir(exist_ok=True, parents=True)
    for lo in range(run.START, run.START + run.SIZE, run.BLOCK):
        if not all(
            (run.OUT / f"{fit}/checks/{t}/block_{lo:03}.json").exists() for fit in FITS for t in f.TASKS
        ):
            continue
        dest = OUT / f"block_{lo:03}.json"
        if dest.exists():
            continue
        errors = {}
        checks = []
        for fit in FITS:
            plan = run.OUT / f"{fit}/plan.json"
            assert f.read(plan)["code"] == file_digest(Path(run.__file__))
            for t in f.TASKS:
                for s in ("standard", "cross"):
                    for i in range(lo, lo + run.BLOCK):
                        r = run.OUT / f"{fit}/{s}/{t}/case_{i:03}.json"
                        data = f.read(r)
                        assert data["plan"] == file_digest(plan)
                        checks.append(file_digest(r))
                        if data["rejected"] is not None:
                            errors.setdefault((t, s, i), []).append(fit)
        results = []
        for t, s, i in errors:
            env = run.evaluate.make_env(t)
            try:
                db = run.novel.Unseen(t)
                hist = run.sense.obtain(t)
                arc = f.Packed(t, "joint")
                probe = run.matched.probe(env, arc, "rtx")
                protocol = protocols.protocol_from_dict(
                    manifests.load_manifest(run.CLEAR / f"manifests/v0.9/{t}/strict-seed0-n100.json")[
                        "protocol"
                    ],
                    strict=True,
                )
                runner._install_task_success(
                    SimpleNamespace(envs=SimpleNamespace(envs=[SimpleNamespace(unwrapped=env)])), t, protocol
                )
                for fit in FITS:
                    net, _, weights = run.prior.models(fit)
                    row = run.trial(net, None, db, env, i, s, "clean", hist[i])
                    images = {}
                    runs = [repeat(env, db, i, row["j"], row["actions"], images) for _ in range(8)]
                    results.append(
                        dict(
                            task=t,
                            s=s,
                            i=i,
                            fit=fit,
                            model=weights["parent"],
                            trial=row,
                            probe=probe,
                            repeats=runs,
                            discarded=errors[t, s, i],
                        )
                    )
                    print(
                        lo,
                        t,
                        s,
                        i,
                        fit,
                        [r["first"] for r in runs],
                        max([0] + [fr["reset"]["maximum"] for r in runs for fr in r["rows"]]),
                        flush=True,
                    )
            finally:
                run.evaluate.close_env(env)
        save_json(
            dest,
            dict(
                code=file_digest(Path(__file__)),
                source=file_digest(Path(run.__file__)),
                checks=checks,
                rows=results,
            ),
        )
        print("block", lo, len(results), flush=True)


if __name__ == "__main__":
    main()
