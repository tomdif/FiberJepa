"""A matched eight-command perturbation on the same frozen Omni controllers."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_escape_cycle as rule
from . import omni_v12_native_visual as test
from .omni_v12_cache import file_digest, save_json

OUT = test.OUT.parent / "escape_visual"
WORKERS = 3
FITS = [42, 3072, 3073]
TASKS = test.TASKS


def earliest(trajectory):
    a = trajectory["actions"]
    keys = trajectory["frames"]
    for i in range(len(keys)):
        commands = np.array(a[: 4 * i]).reshape(i, 4, len(a[0]))
        if any(rule.stuck(keys[: i + 1], commands)):
            return i
    return None


def episode(env, net, pair, d, kind, base, first):
    x, g = pair
    runner = rule.Recovery(kind, d)
    actor = test.Controller(net, g, d)
    frames = []
    tape = []
    scores = []
    tic = time.monotonic()
    while True:
        if len(tape) % 4 == 0:
            key = test.digest(x)
            frames.append(key)
            if len(tape) <= 4 * first and key != base["frames"][len(tape) // 4]:
                return dict(rejected="image prefix", steps=len(tape))
            if runner.pending is not None:
                actor = test.Controller(net, g, d)
            u = runner.block(key, lambda: actor.block(x))
            if len(tape) < 4 * first and not np.array_equal(u, base["actions"][len(tape) : len(tape) + 4]):
                return dict(rejected="action prefix", steps=len(tape))
            assert u.dtype == np.float32 and u.shape == (4, d) and np.abs(u).max() <= 1
        a = u[len(tape) % 4].copy()
        tape.append(a)
        x, _, term, cut, info = env.step(a.copy())
        scores.append(float(info["success"]))
        if term or cut:
            break
        assert len(tape) < env.spec.max_episode_steps
    if not runner.records or runner.records[0]["step"] != 4 * first:
        return dict(rejected="termination prefix", steps=len(tape))
    act = np.stack(tape)
    return dict(
        actions=act.tolist(),
        sha=test.digest(act),
        terminal=bool(term),
        cut=bool(cut),
        frames=frames,
        last=test.digest(x),
        success=scores[-1],
        first=next((j + 1 for j, s in enumerate(scores) if s), 0),
        peak=max(scores),
        seconds=time.monotonic() - tic,
        steps=len(tape),
        events=runner.records,
    )


def compare(env, models, j, i, src):
    record = test.read(src)
    assert record["plan"] == file_digest(test.OUT / "plan_0.json")
    assert record["j"] == j and record["i"] == i and record["goal"] == i + 1
    key = record["keys"][0]
    data = dict(j=j, i=i, parent=file_digest(src), steps=0, resets=0, rows={}, rejected=None)
    if "rejected" in record:
        data["rejected"] = "parent"
        return data
    for fit in FITS:
        name = f"absolute_{fit}"
        orig = record["rows"][name]
        first = earliest(orig)
        item = dict(change=first, branches={})
        data["rows"][name] = item
        if first is None:
            continue
        for kind in rule.KINDS:
            pair = test.reset(env, key, i + 1)
            data["resets"] += 1
            if [test.digest(z) for z in pair] != [record["initial"], record["target"]]:
                data["rejected"] = "reset"
                return data
            row = episode(env, models[name], pair, record["axes"], kind, orig, first)
            data["steps"] += row["steps"]
            item["branches"][kind] = row
            if "rejected" in row:
                data["rejected"] = row["rejected"]
                return data
            print(
                f"{j} {i} {fit} {kind} {first} {len(row['events'])} {row['success']} {row['seconds']:.1f}",
                flush=True,
            )
    return data


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", required=True, type=int, choices=range(WORKERS))
    w = p.parse_args().worker
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    models, weights = test.controllers()
    OUT.mkdir(exist_ok=True, parents=True)
    plan = OUT / f"plan_{w}.json"
    spec = dict(
        code=file_digest(Path(__file__)),
        policy=file_digest(Path(rule.__file__)),
        baseline=file_digest(Path(test.__file__)),
        parent=file_digest(test.OUT / "plan_0.json"),
        weights=weights,
        tasks=TASKS,
        workers=WORKERS,
        rounds=1,
        fits=FITS,
        kinds=list(rule.KINDS),
        seed=rule.SEED,
        history=rule.HISTORY,
        criterion="One rule for all environments. The 20 native OGBench development starts from round one. Freeze each trained Absolute model. Apply the intervention at the first eligible point after at least five command blocks and again after at least five ordinary blocks. The last four images must be identical or four successive changes of the command block must have at most 1 percent of the current squared energy with mean square above .01. Issue eight bounded commands with loop or retrace order. Restart action history. All eight commands count against the native deadline. If no trigger occurs, reuse the unchanged reference trajectory. Require all triggering branches to reproduce reset and all pre-intervention frame and action bytes. Primary comparison Loop against unmodified Absolute on native final success. Check Undo as a matched control and report intervention counts. No condition on success for inclusion.",
    )
    if plan.exists():
        assert test.read(plan) == spec
    else:
        save_json(plan, spec)
    lock = file_digest(plan)
    pending = [(j, i) for j in range(len(TASKS)) for i in range(5) if (j * 5 + i) % WORKERS == w]
    while pending:
        ready = [(j, i) for j, i in pending if (test.OUT / TASKS[j] / f"case_{i:03}.json").is_file()]
        if not ready:
            time.sleep(20)
            continue
        j, i = ready[0]
        pending.remove((j, i))
        t = TASKS[j]
        path = OUT / t / f"case_{i:03}.json"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            assert test.read(path)["plan"] == lock
            continue
        env = test.gym.make(t)
        try:
            env.reset(seed=3141777, options={"task_id": 1})
            from OpenGL import GL

            GL.glGetError()
            renderer = GL.glGetString(GL.GL_RENDERER).decode()
            assert "llvmpipe" in renderer
            z = compare(env, models, j, i, test.OUT / t / path.name)
            save_json(path, dict(plan=lock, task=t, renderer=renderer, **z))
            print("done", w, j, i, z["rejected"], flush=True)
        finally:
            env.close()
            for k, v in tuple(vars(env.unwrapped).items()):
                if k.endswith("renderer") and hasattr(v, "close"):
                    v.close()


if __name__ == "__main__":
    run()
