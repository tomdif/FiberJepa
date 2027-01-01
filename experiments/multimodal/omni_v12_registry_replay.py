"""Replay the released v5 registered commands in all four RTX environments."""

from pathlib import Path

import numpy as np

from fiber import evaluate

from . import omni_v12_foundation_eval as fn
from .omni_v12_cache import file_digest, save_json


def check(group):
    pub = fn.BASE / "results/multimodal/omni_v5" / group / "fiber_v5_omni"
    out = fn.OUT.parent / "release_replay" / group
    out.mkdir(exist_ok=True, parents=True)
    for task in fn.TASKS:
        dest = out / f"{task}.json"
        if dest.exists():
            continue
        f = pub / f"{task}_omni_cem.json"
        d = fn.read(f)
        cert = fn.read(f.with_suffix(".verified.json"))
        cfg = d["config"]
        assert cert["sha256"] == file_digest(f) and cert["replay_verified"]
        assert cfg["offset"] == 25 and cfg["budget"] == 50 and cfg["commit"] == 4 and cfg["task"] == task
        db = fn.Packed(task, group)
        env = evaluate.make_env(task)
        rows = []
        try:
            for i, r in enumerate(d["records"]):
                assert all(r[k] == db.fields[k][i] for k in ["row", "episode", "start"])
                a = np.array(r["actions"], dtype="<f4")
                assert a.shape == ((r["first_hit"] or 50), db.axes) and abs(a).max() <= 1.0
                assert fn.sha(np.pad(a, ((0, 50 - len(a)), (0, 0)))) == r["actions_sha256"]
                db.configure(env, i, i)
                first = 0
                for j, u in enumerate(a, 1):
                    _, _, hit, trunc, _ = env.step(u.astype(np.float64))
                    assert not trunc
                    if hit:
                        first = j
                        break
                rows.append([r["row"], r["first_hit"], first])
        finally:
            evaluate.close_env(env)
        assert len(rows) == 256
        save_json(
            dest,
            dict(
                source=file_digest(Path(__file__)),
                runner=file_digest(Path(fn.__file__)),
                env=file_digest(Path(evaluate.__file__)),
                cert=cert,
                config=cfg,
                rows=rows,
            ),
        )
        print(
            group,
            task,
            sum(x[1] > 0 for x in rows),
            sum(x[2] > 0 for x in rows),
            sum(x[1] != x[2] for x in rows),
            flush=True,
        )


if __name__ == "__main__":
    check("joint")
    check("confirm")
