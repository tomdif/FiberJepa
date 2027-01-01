"""Check command distributions against demonstrations and unrelated goals."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_chord_transfer as protocol
from . import omni_v12_energy_policy as method
from . import omni_v12_sequence_eval as reference
from .omni_v12_cache import file_digest, save_json

f = reference.f
OUT = reference.OUT.parent / "energy_recorded"
WIDTH = 24


def forecasts(models, tensor, other, cmd, mask):
    encode = lambda a: models["chord"].encoder(torch.from_numpy(a.copy()).cuda())
    before, now, goal = [encode(tensor[:, j]) for j in (3, 4, 10)]
    bad = encode(other)
    items = {}
    for k, visible, target in [
        ("goal", 1.0, goal),
        ("wrong", 1.0, bad),
        ("empty", 0.0, goal),
        ("wrong_empty", 0.0, bad),
    ]:
        valid = now.new_full((len(now), 1), visible)
        out, paths = method.predict(models, before, now, target, cmd[:, 3], mask, valid)
        items[k] = dict(chord=out["chord"], **paths)
    return items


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
        criterion="Use all 25 original panels and preserve paired views. Compare full distributions by energy score and the unmodified Chord forecast treated as a point mass. Check the matched distance-only fit, decoy goals, missing history and immediate command RMSE for all five deterministic summaries. Same model per fit. No dynamics changed. Store active candidates for separate scoring.",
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
                guesses = forecasts(models, tensor, other, cmd, mask)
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
                        paths={
                            mode: {k: v[r, ..., :d].tolist() for k, v in pack.items()}
                            for mode, pack in guesses.items()
                        },
                    )
                )
        save_json(dest, dict(plan=lock, group=group, rows=rows, seconds=time.monotonic() - tic))
        print(group, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
