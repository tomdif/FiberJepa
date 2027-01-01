"""Can an online inverse fit on three achieved goals steer the next command?"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_chord_transfer as protocol
from . import omni_v12_hindsight_direct as method
from . import omni_v12_sequence_eval as reference
from .omni_v12_cache import file_digest, save_json

f = reference.f
OUT = reference.OUT.parent / "hindsight_recorded"
WIDTH = 24


def directions(head, x, decoy, past, mask):
    # The only supplied images are the prefix through step 16, the
    # requested goal and a wrong goal. No intervening future is passed.
    assert x.shape[1] == 6 and past.shape[1] == 4
    z = [head.encoder(torch.from_numpy(x[:, q].copy()).cuda()) for q in range(6)]
    available = mask.new_ones(len(mask), 1)

    def steer(t, target):
        return head(z[t - 1], z[t], target, past[:, t - 1], mask, available, "chord")

    neutral = torch.stack([steer(t, z[t]) for t in range(1, 5)], 1)
    reached = torch.stack([steer(t, z[t + 1]) for t in range(1, 4)], 1)
    trial = steer(4, z[5])
    wrong = steer(4, head.encoder(torch.from_numpy(decoy).cuda()))
    est = reached - neutral[:, :3]
    obs = past[:, 1:4] - neutral[:, :3]
    answer = {"neutral": neutral, "achieved": reached, "chord": trial, "wrong": wrong}
    for k in ("calibrated", "shifted"):
        gain, stats = method.factor(est, obs, k == "shifted")
        answer[k] = method.correct(trial, neutral[:, 3], gain)
        answer[k + "_wrong"] = method.correct(wrong, neutral[:, 3], gain)
        answer[k + "_stats"] = stats
    return answer


@torch.inference_mode()
def run():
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
        parent=file_digest(baseline),
        code=file_digest(Path(__file__)),
        direct=file_digest(Path(method.__file__)),
        policy=file_digest(Path(method.policy.__file__)),
        reader=file_digest(parent),
        fit=file_digest(method.FITS / "plan.json"),
        weights=weights,
        groups=list(groups),
        width=WIDTH,
        criterion="All 25 previous recorded panels with the exact locked reader and scoring code. Use the same frozen Chord and supplement its ordinary inputs with the first three observed transitions that have command history. Regress the action relative to keeping the same target on the prediction relative to keeping that target. Require at least 15% improvement over unit gain in leave-one-out squared error. Shift the observed corrections across the three past steps as a placebo. No new weights or future images except the requested goal. Evaluate next command RMSE and goal dependence, all 25 groups and original recording-level resampling.",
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
                result = directions(models["chord"], tensor[:, [0, 1, 2, 3, 4, 10]], other, cmd[:, :4], mask)
            for r in range(n):
                q = i + r
                value = {
                    k: (v[r] if k.endswith("_stats") else v[r, ..., :d]).tolist() for k, v in result.items()
                }
                rows.append(
                    dict(
                        i=q,
                        id=ids[q],
                        images=hashes[q],
                        wrong=(q + 1) % len(x),
                        past=cmd[r, :4, :, :d].tolist(),
                        target=cmd[r, 4, :, :d].tolist(),
                        values=value,
                    )
                )
        save_json(dest, dict(plan=lock, group=group, rows=rows, seconds=time.monotonic() - tic))
        print(group, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
