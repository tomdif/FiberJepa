"""Measure motion from RGB pairs without task IDs, state or annotations.

Retain global motion as well as motion relative to the spatial mean. This
makes camera translation observable in environments where the camera moves.
No optical flow is computed on intermediate images of the target trajectory.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_branch_fit as bank
from . import omni_v12_sequence_eval as seq
from .omni_v12_cache import file_digest, save_json

ROOT = bank.OUT.parent / "optic_replay"
CACHE = Path("scratch/v12_optic_replay")
read = bank.read
HISTORY = [(j, j + 1) for j in range(6)]
FUTURES = [(j, j + 4) for j in range(4, 7)]
TESTS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 8), (8, 4), (4, 0), (4, 9)]
WIDTH = 7
CHANNELS = 8


def field(a, b):
    f = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mu = cv2.mean(f)[:2]
    x = f - np.array(mu, np.float32)
    length = cv2.magnitude(x[..., 0], x[..., 1])[..., None]
    stats = np.concatenate([x, x * length, length, length**2, f], axis=-1)
    values = cv2.resize(stats, (WIDTH, WIDTH), interpolation=cv2.INTER_AREA)
    return np.arcsinh(values).astype(np.float16)


def extract(rgb, pairs):
    g = [cv2.cvtColor(v, cv2.COLOR_RGB2GRAY) for v in rgb]
    return np.stack([field(g[i], g[j]) for i, j in pairs])


def write(name, lk, images, u, mask, pairs, ref):
    raw = CACHE / (name + ".npz")
    record = ROOT / (name + ".json")
    if record.exists():
        r = read(record)
        assert r["plan"] == lk and r["sha"] == file_digest(raw) and r["ref"] == ref
        return
    assert not raw.exists()
    tic = time.monotonic()
    n = len(u)
    with ThreadPoolExecutor(max_workers=8) as executor:
        f = np.stack(list(executor.map(lambda x: extract(x, pairs), images)))
    assert np.isfinite(f).all() and f.shape == (n, len(pairs), WIDTH, WIDTH, CHANNELS)
    assert u.shape == (n, 10, 4, 8) and mask.shape == (n, 8)
    temp = raw.with_suffix(".part.npz")
    np.savez(temp, flow=f, actions=u, mask=mask)
    temp.rename(raw)
    save_json(
        record,
        dict(
            plan=lk,
            name=name,
            n=n,
            ref=ref,
            shape=list(f.shape),
            sha=file_digest(raw),
            seconds=time.monotonic() - tic,
        ),
    )
    print("verified", name, n, round(time.monotonic() - tic, 1), flush=True)


def run():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.21)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    groups = seq.files()
    CACHE.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "plan.json"
    src = bank.OUT / "plan.json"
    parents = read(src)
    spec = dict(
        code=file_digest(Path(__file__)),
        parent=file_digest(src),
        loader=file_digest(Path(bank.__file__)),
        training=parents["groups"],
        groups=list(groups),
        evaluation=file_digest(seq.OUT / "plan.json"),
        reader=file_digest(Path(seq.__file__)),
        cv2=cv2.__version__,
        train=[list(x) for x in HISTORY + FUTURES],
        test=[list(x) for x in TESTS],
        criterion="Train solely on previously registered nine-source replay. Represent motion in a 7 by 7 grid using Farneback on pairs of 112-pixel grayscale images. Keep both global and relative motion. Six single-block history pairs and three 16-command target pairs. For the 25 existing panels extract only four historical transitions and each of the four goal conditions with the candidate order in sequence_eval. No intervening target observations, task-specific features or robot state. Freeze the arrays separately before fitting.",
    )
    if path.exists():
        assert read(path) == spec
    else:
        save_json(path, spec)
    lk = file_digest(path)
    print("sealed", lk, flush=True)
    if not (ROOT / "train.json").exists():
        (x, u, mask), sizes, index = bank.replay()
        assert parents["groups"] == sizes and parents["inputs"] == index and len(sizes) == 9
        write(
            "train",
            lk,
            x.cpu().numpy(),
            u.cpu().numpy(),
            mask.cpu().numpy(),
            HISTORY + FUTURES,
            spec["parent"],
        )
        del x, u, mask
        torch.cuda.empty_cache()
    else:
        assert (
            read(ROOT / "train.json")["sha"] == file_digest(CACHE / "train.npz")
            and read(ROOT / "train.json")["plan"] == lk
        )
    for name, info in groups.items():
        if (ROOT / (name + ".json")).exists():
            assert (
                read(ROOT / (name + ".json"))["sha"] == file_digest(CACHE / (name + ".npz"))
                and read(ROOT / (name + ".json"))["plan"] == lk
            )
            continue
        x, u, ids, hashes = seq.get(*info)
        n = len(u)
        ref = seq.OUT / (name + ".json")
        old = read(ref)
        assert (
            old["plan"] == spec["evaluation"]
            and [r["id"] for r in old["rows"]] == ids
            and [r["images"] for r in old["rows"]] == hashes
        )
        assert [r["choices"] for r in old["rows"]] == seq.options(n).tolist()
        rgb = np.stack(
            [[cv2.resize(v, (112, 112), interpolation=cv2.INTER_LINEAR) for v in row[:9]] for row in x]
        )
        rgb = np.concatenate([rgb, np.roll(rgb[:, 8:9], -1, axis=0)], axis=1)
        d = u.shape[-1]
        mask = np.zeros((n, 8), np.float32)
        mask[:, :d] = 1
        cmd = np.pad(np.clip(u, -1.0, 1.0).astype(np.float32), ((0, 0), (0, 0), (0, 0), (0, 8 - d)))
        write(name, lk, rgb, cmd, mask, TESTS, file_digest(ref))


if __name__ == "__main__":
    run()
