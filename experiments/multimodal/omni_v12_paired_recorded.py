"""Check whether the direct inverse uses the requested image on 25 groups.

Only images three and four, block three and image ten are available to
the policy. A control switches to another recording's final image. The
one-step response test comes after these predictions and uses other
commands from the same recording as distractors.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_chord_transfer as protocol
from . import omni_v12_paired_direct as method
from . import omni_v12_sequence_eval as reference
from .omni_v12_cache import file_digest, save_json

f = reference.f
OUT = reference.OUT.parent / "paired_recorded"
WIDTH = 24

forecast = protocol.forecast
run_batch = protocol.run_batch


@torch.inference_mode()
def run():
    global OUT
    seed = method.parse().seed
    OUT = OUT / str(seed)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.1)
    cv2.setNumThreads(1)
    f.seed(8435)
    models, weights = method.load()
    baseline = protocol.OUT / "plan.json"
    assert f.read(baseline)["code"] == file_digest(Path(protocol.__file__))
    groups = reference.files()
    parent = reference.OUT / "plan.json"
    assert f.read(parent)["groups"] == list(groups) and f.read(parent)["code"] == file_digest(
        Path(reference.__file__)
    )
    book = dict(
        seed=seed,
        parent=file_digest(baseline),
        code=file_digest(Path(__file__)),
        direct=file_digest(Path(method.__file__)),
        policy=file_digest(Path(method.policy.__file__)),
        reader=file_digest(parent),
        fit=file_digest(method.FITS / "plan.json"),
        weights=weights,
        groups=list(groups),
        width=WIDTH,
        criterion="All 25 previous recorded panels with the exact locked reader and scoring code. Repeat the original 25 panels for each of three complete base seeds (42, 3072 and 3073). Compare the original Chord, matched Replay and Absolute 2000-step extensions. Resample entire demonstrations within panels, all views and seeds together. Report RMSE, command recognition and intervention on final image. Native and recorded losses block promotion. No tuning, IDs or specialist weights.",
    )
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "plan.json"
    if path.exists():
        assert f.read(path) == book
    else:
        save_json(path, book)
    lock = file_digest(path)
    print("sealed", lock, flush=True)
    for group, spec in groups.items():
        dest = OUT / (group + ".json")
        if dest.exists():
            assert f.read(dest)["plan"] == lock
            continue
        tic = time.monotonic()
        x, u, ids, hashes = reference.get(*spec)
        rows = []
        d = u.shape[-1]
        for i in range(0, len(x), WIDTH):
            a = x[i : i + WIDTH]
            n = len(a)
            tensor = np.stack([method.source.resize(rgb) for rgb in a])
            assert [
                f.sha(np.stack([cv2.resize(y, (224, 224), interpolation=cv2.INTER_LINEAR) for y in rgb]))
                for rgb in a
            ] == hashes[i : i + n]
            other = method.source.resize(x[(np.arange(i, i + n) + 1) % len(x), 10])
            cmd = torch.from_numpy(u[i : i + n].copy()).to("cuda", dtype=torch.float).clamp(-1, 1)
            cmd = torch.nn.functional.pad(cmd, (0, 8 - d))
            mask = cmd.new_zeros(n, 8)
            mask[:, :d] = 1.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                guesses = {
                    k: run_batch(net, "chord", tensor, other, cmd[:, 3], mask) for k, net in models.items()
                }
                losses = {k: forecast(net, tensor, cmd, mask) for k, net in models.items()}
            six = cmd.new_full((n,), 6, dtype=torch.int64)
            truth = method.policy.moments(torch.nn.functional.pad(cmd[:, 4:10], (0, 0, 0, 0, 0, 2)), six)
            for r in range(n):
                q = i + r
                rows.append(
                    dict(
                        i=q,
                        id=ids[q],
                        images=hashes[q],
                        wrong=(q + 1) % len(x),
                        previous=cmd[r, 3, :, :d].tolist(),
                        target=cmd[r, 4, :, :d].tolist(),
                        truth=truth[r, :, :d].tolist(),
                        commands={
                            k: {m: g[r, :, :d].tolist() for m, g in pred.items()}
                            for k, pred in guesses.items()
                        },
                        errors={k: e[r].tolist() for k, e in losses.items()},
                    )
                )
        save_json(dest, dict(plan=lock, group=group, rows=rows, seconds=time.monotonic() - tic))
        print(group, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
