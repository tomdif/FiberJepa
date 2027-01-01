"""Execute closed-loop policies on goals made with shared prefix commands.

Four goals per retained development start. Final observations are scored
against all four images so the wrong-goal control has exactly the same
actions as the correct-goal policy, with the target reassigned.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_paired_choice as choice
from .omni_v12_cache import file_digest, save_json

s = choice.data.s
read = s.read
OUT = choice.OUT.parent / "paired_roll"
CACHE = Path("scratch/v12_paired_roll")
WORKERS = 8
SPLIT = "reserved"

from . import omni_v12_branch_roll as original

score = original.score
execute = original.execute


def run():
    global OUT, CACHE
    args = choice.method.parse(worker=True)
    w = args.worker
    seed_id = args.seed
    OUT = OUT / str(seed_id)
    CACHE = CACHE / str(seed_id)
    choice.OUT = choice.OUT / str(seed_id)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.09)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    heads, hashes = choice.method.load()
    book = read(choice.data.PLAN)
    base = choice.OUT / "plan.json"
    assert read(base)["code"] == file_digest(Path(choice.__file__)) and read(base)["weights"] == hashes
    assert read(base)["split"] == SPLIT and read(base)["data"] == file_digest(choice.data.PLAN)
    source = {k: file_digest(choice.OUT / (k + ".json")) for k in s.TASKS}
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    path = OUT / f"plan_{w}.json"
    spec = dict(
        seed=seed_id,
        original=file_digest(Path(original.__file__)),
        code=file_digest(Path(__file__)),
        sim=file_digest(Path(s.evaluate.__file__)),
        collector=file_digest(Path(s.__file__)),
        policy=file_digest(Path(choice.method.policy.__file__)),
        direct=file_digest(Path(choice.method.__file__)),
        weights=hashes,
        source=source,
        parent=file_digest(base),
        workers=WORKERS,
        split=SPLIT,
        budget=24,
        criterion="All 493 reserved starts per training seed and all four final images, ties retained. Execute every policy for 24 commands, replanning every four. On termination hold the final image. Start observation and first prediction are checked against the earlier records. Compare mean final RGB MSE with replay, Chord, zero control and the same policy aiming for the three other goals, paired by start within each environment. Bootstrap intervals, include interaction costs. This measures image reaching under synthetic actions, not native task success.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lock = file_digest(path)
    print("sealed", w, lock, flush=True)
    for t in s.TASKS:
        tic = time.monotonic()
        pred = read(choice.OUT / (t + ".json"))
        assert pred["plan"] == file_digest(base)
        records = {r["i"]: r for r in pred["rows"]}
        lo = 16 * w
        key = f"{t}_{SPLIT}_{lo:04}"
        dst = OUT / (key + ".json")
        end = CACHE / (key + ".npz")
        if dst.exists():
            assert read(dst)["plan"] == lock and read(dst)["sha"] == file_digest(end)
            continue
        part = s.OUT / (key + ".json")
        src = s.CACHE / (key + ".npz")
        assert book["parts"][part.name] == file_digest(part) and file_digest(src) == read(part)["sha"]
        with np.load(src) as raw:
            idx = raw["index"].tolist()
            starts = raw["context"]
            targets = raw["goals"][:, :, -1]
        rows = []
        frames = []
        env = s.evaluate.make_env(t)
        try:
            for i in idx:
                if i not in book["ids"][SPLIT][t]:
                    continue
                j = idx.index(i)
                r = read(part)["rows"][i - lo]
                seed, pre, _ = s.tape(t, SPLIT, i, r["axes"])
                x = starts[j]
                g = targets[j]
                rec = records[i]["pred"]["6"]
                assert rec["images"] == r["endpoints"] == [s.sha(y) for y in g]
                assert r["context"] == s.sha(x) and r["seed"] == seed
                d = r["axes"]
                assert env.action_space.shape == (d,)
                results = {}
                frames.extend(g)
                for name, model in [("zero", None), *heads.items()]:
                    trials = []
                    for m in range(1 if model is None else 4):
                        check = None if model is None else rec["actions"][name][m]
                        final, data = execute(env, seed, pre, x, g[m], d, model, check)
                        data["mse"] = score(final, g)
                        frames.append(final)
                        trials.append(data)
                    results[name] = trials
                rows.append(
                    dict(
                        i=i,
                        seed=seed,
                        history=len(pre),
                        current=s.sha(x[1]),
                        start=score(x[1], g),
                        results=results,
                    )
                )
                print(w, t, i, round(time.monotonic() - tic, 1), flush=True)
        finally:
            s.evaluate.close_env(env)
        assert not end.exists()
        temp = end.with_suffix(".part.npz")
        np.savez_compressed(temp, rgb=np.stack(frames))
        temp.rename(end)
        save_json(
            dst,
            dict(plan=lock, domain=t, lo=lo, rows=rows, sha=file_digest(end), seconds=time.monotonic() - tic),
        )


if __name__ == "__main__":
    run()
