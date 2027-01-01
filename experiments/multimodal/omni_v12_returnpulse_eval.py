"""Estimate a new hidden command transform using only one signed sweep."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_alignment_eval as prior
from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_recourse_eval as get
from . import omni_v12_returnpulse as policy
from .omni_v12_cache import file_digest, save_json

BASE = f.OUT.parent / "comparison/returnpulse"
OFFSETS = [0, 32, 64, 96]
CONDITIONS = ["ordinary", "signed", "dense"]


def collect(env, db, kind, i, seed):
    d = db.axes
    mapping = prior.transform(d, kind, seed)
    commands = policy.probes(d).numpy()
    n = 0
    reset = True
    idx = i
    obs = []
    prev = []
    dest = []
    audit = []
    while n < len(commands):
        if reset:
            assert idx < i + 32
            f.seed(910248 + idx)
            db.configure(env, idx, idx)
            idx += 1
            now = env.render().copy()
            p = now.copy()
        u = commands[n]
        applied = np.clip(u @ mapping, -1.0, 1.0)
        for j in range(4):
            _, _, done, trunc, _ = env.step(applied.copy())
            assert not trunc
            if done:
                break
        row = dict(
            i=idx - 1,
            episode=int(db.fields["episode"][idx - 1]),
            steps=j + 1,
            block=n,
            reset=bool(reset),
            done=bool(done),
            issued=u.tolist(),
        )
        if j == 3:
            later = env.render().copy()
            row.update(start=f.sha(now), end=f.sha(later), previous=f.sha(p))
            obs.append(now)
            prev.append(p)
            dest.append(later)
            p, now = now, later
            n += 1
        audit.append(row)
        reset = done
    return tuple(torch.from_numpy(np.stack(x)) for x in (prev, obs, dest)), audit, mapping


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.20)
    f.seed(8435)
    net, ssl = get.load()
    BASE.mkdir(parents=True, exist_ok=True)
    path = BASE / "plan.json"
    plan = dict(
        code=file_digest(Path(__file__)),
        actor=file_digest(Path(policy.__file__)),
        old=file_digest(Path(policy.old.__file__)),
        prior=file_digest(Path(prior.__file__)),
        loader=file_digest(Path(get.__file__)),
        model=get.WEIGHT,
        source="joint",
        offsets=OFFSETS,
        seeds=[310337 + i * 911 for i in OFFSETS],
        conditions=CONDITIONS,
        tasks=f.TASKS,
        registry={t: file_digest(f.SOURCE / f"{t}.json") for t in f.TASKS},
        criterion="Fresh actuator transforms, same interventions on every domain. Eight commands per axis plus partial blocks lost at termination. Evaluate guard estimate against unmodified action coordinates, pure forward, inverse, permutation and rotation. Preserve ordinary identity. No use of grades for choosing the map.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    for t in f.TASKS:
        folder = BASE / t
        folder.mkdir(exist_ok=True)
        guard = folder / "guard.json"
        if guard.exists():
            assert f.read(guard)["plan"] == lock
            continue
        env = evaluate.make_env(t)
        try:
            db = f.Packed(t, "joint")
            pre = matched.probe(env, db, "rtx")
            tic = time.monotonic()
            for i, seed in zip(OFFSETS, plan["seeds"], strict=True):
                for kind in CONDITIONS:
                    dst = folder / f"{kind}_{i}.json"
                    if dst.exists():
                        assert f.read(dst)["plan"] == lock
                        continue
                    images, audit, b = collect(env, db, kind, i, seed)
                    features = policy.readout(net, ssl, *images, db.axes)
                    features = {k: v.cpu() for k, v in features.items()}
                    estimates, out = policy.identify(
                        policy.probes(db.axes), features["errors"], features["forward"], features["inverse"]
                    )
                    costs = {
                        k: float(np.linalg.norm(v.numpy() - b) / np.sqrt(db.axes))
                        for k, v in estimates.items()
                    }
                    total = sum(v["steps"] for v in audit)
                    save_json(
                        dst,
                        dict(
                            plan=lock,
                            task=t,
                            offset=i,
                            kind=kind,
                            seed=seed,
                            axes=db.axes,
                            interactions=total,
                            records=audit,
                            environment=b.tolist(),
                            response={k: a.tolist() for k, a in features.items()},
                            matrices={k: v.tolist() for k, v in estimates.items()},
                            diagnostic=out,
                            errors=costs,
                        ),
                    )
                    print(t, i, kind, total, [round(v, 3) for v in costs.values()], flush=True)
            post = matched.probe(env, db, "rtx")
            save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
        finally:
            evaluate.close_env(env)


if __name__ == "__main__":
    run()
