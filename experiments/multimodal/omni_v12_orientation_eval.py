"""Screen simultaneous action and display conventions without hidden information."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from fiber import evaluate

from . import omni_v12_foundation_eval as f
from . import omni_v12_matched as matched
from . import omni_v12_orientation as policy
from . import omni_v12_recourse_eval as get
from . import omni_v12_returnpulse_eval as prior
from .omni_v12_cache import file_digest, save_json

BASE = f.OUT.parent / "comparison/orientation"
OFFSETS = [128, 160, 192, 224]
CONDITIONS = ["ordinary", "signed"]


def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18)
    f.seed(8435)
    net, ssl = get.load()
    BASE.mkdir(parents=True, exist_ok=True)
    path = BASE / "plan.json"
    choices = np.random.default_rng(2600309).choice(np.arange(1, 8), 4, replace=False).tolist()
    plan = dict(
        code=file_digest(Path(__file__)),
        actor=file_digest(Path(policy.__file__)),
        old=file_digest(Path(policy.pulse.__file__)),
        prior=file_digest(Path(prior.__file__)),
        loader=file_digest(Path(get.__file__)),
        model=get.WEIGHT,
        source="joint",
        offsets=OFFSETS,
        seeds=[491103 + i * 157 for i in OFFSETS],
        displays=choices,
        conditions=CONDITIONS,
        tasks=f.TASKS,
        registry={t: file_digest(f.SOURCE / f"{t}.json") for t in f.TASKS},
        criterion="Four unseen sets of control transformations. For every sequence evaluate ordinary and altered displays. Score ability to recover correct convention and cost in ordinary environments. Joint primary, appearance and dynamics controls. Same calibration effort as the single signed sweep. Only discrete synthetic display changes, no pose information.",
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
            for i, seed, display in zip(OFFSETS, plan["seeds"], choices, strict=True):
                for kind in CONDITIONS:
                    dst = folder / f"{kind}_{i}.json"
                    if dst.exists():
                        assert f.read(dst)["plan"] == lock
                        continue
                    images, audit, b = prior.collect(env, db, kind, i, seed)
                    outputs = {}
                    for raw in [0, display]:
                        camera = [policy.transform(x, raw) for x in images]
                        table = {}
                        for candidate in range(8):
                            data = tuple(policy.transform(y, candidate) for y in camera)
                            response = policy.evidence(net, ssl, data, db.axes)
                            table[candidate] = {k: v.cpu() for k, v in response.items()}
                        rows = policy.infer(table, db.axes)
                        picks = policy.pick(rows)
                        errors = {
                            k: float(np.linalg.norm(np.array(rows[n]["map"]) - b) / np.sqrt(db.axes))
                            for k, n in picks.items()
                        }
                        outputs[str(raw)] = dict(
                            raw=raw,
                            target=policy.inverse(raw),
                            estimates=rows,
                            pick=picks,
                            errors=errors,
                            response=[{k: z.tolist() for k, z in v.items()} for v in table.values()],
                        )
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
                            display=display,
                            results=outputs,
                        ),
                    )
                    print(
                        t,
                        i,
                        kind,
                        total,
                        display,
                        [v["pick"]["joint"] == v["target"] for v in outputs.values()],
                        flush=True,
                    )
            post = matched.probe(env, db, "rtx")
            save_json(guard, dict(plan=lock, before=pre, after=post, seconds=time.monotonic() - tic))
        finally:
            evaluate.close_env(env)


if __name__ == "__main__":
    run()
