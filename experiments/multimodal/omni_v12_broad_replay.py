"""Add visual training clips from two further archives to the shared replay.
Only image sequences, episode/step keys and issued actions are opened.
The evaluation ID lists certify separation and never supply model inputs.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_ordinal_fit as order
from . import omni_v12_outcomes as clips
from .omni_v12_cache import file_digest, save_json

f = clips.f
OUT = order.OUT.parent / "broad_replay"
CACHE = Path("scratch/v12_broad_replay")
COUNT = 384
SEED = 95174631
INPUTS = dict(libero=["rgb", "wrist"], cria=["rgb"])


def sources():
    records = {}
    for t in INPUTS:
        base = Path("scratch/joint") / t
        test = clips.archive(t + "_rgb")
        splits = [base / (v + ".npz") for v in ["train", "dev", "test"]] + [test]
        batches = {}
        seen = set()
        for path in splits:
            with np.load(path, allow_pickle=False) as data:
                e = data["episode"]
                ids, row, n = np.unique(e, return_index=True, return_counts=True)
                assert (np.diff(e) != 0).sum() + 1 == len(ids) and len(set(ids) & seen) == 0
                seen.update(ids)
                if path == splits[0]:
                    steps = data["step"]
                    assert (np.diff(steps)[np.diff(e) == 0] == 1).all()
                    rng = np.random.default_rng(SEED)
                    pos = np.sort(rng.choice(np.flatnonzero(n >= 41), COUNT, replace=False))
                    starts = [int(rng.integers(n[k] - 40)) for k in pos]
                    keys = dict(
                        ids=ids[pos].tolist(),
                        selected=pos.tolist(),
                        rows=row[pos].tolist(),
                        starts=starts,
                        lengths=n.tolist(),
                    )
                batches[path.stem] = dict(ids=ids.tolist(), archive=file_digest(path))
        assert (
            batches[test.stem]["archive"] == f.read(clips.OUT / "plan.json")["registry"][t + "_rgb"]["input"]
        )
        records[t] = dict(clips=keys, batches=batches)
    return records


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.14)
    f.seed(8435)
    net, ssl = clips.get.load()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    registry = sources()
    path = OUT / "plan.json"
    plan = dict(
        model=clips.get.WEIGHT,
        parent=file_digest(order.OUT / "plan.json"),
        held=file_digest(clips.OUT / "plan.json"),
        code=file_digest(Path(__file__)),
        prepare=file_digest(Path(clips.__file__)),
        seed=SEED,
        n=COUNT,
        inputs=INPUTS,
        registry=registry,
        criterion="Mix all five previous sources and both additional archives for temporal order training. Use the train split only. Each additional archive contributes 384 records. Both simultaneous views of the same scene share the source sampling probability. No task branches or balancing by evaluation outcomes. Check held and test episodes by identifier. No touch, labels, rewards or states.",
    )
    if path.exists():
        assert f.read(path) == plan
    else:
        save_json(path, plan)
    lock = file_digest(path)
    for t, views in INPUTS.items():
        data = registry[t]["clips"]
        frame = np.asarray(data["rows"]) + data["starts"]
        with np.load(Path("scratch/joint") / t / "train.npz", allow_pickle=False) as batch:
            assert batch["episode"][frame].tolist() == data["ids"] == batch["episode"][frame + 40].tolist()
            cmd = batch["action"][frame[:, None] + np.arange(40)].reshape(COUNT, 10, 4, -1)
            assert np.isfinite(cmd).all() and abs(cmd).max() <= 1.00001
            for key in views:
                tic = time.monotonic()
                name = t + "_" + key
                dest = OUT / (name + ".json")
                file = CACHE / (name + ".npy")
                if dest.exists():
                    assert f.read(dest)["sha"] == file_digest(file) and f.read(dest)["plan"] == lock
                    continue
                assert not file.exists()
                tmp = file.with_suffix(".part.npy")
                z = np.lib.format.open_memmap(tmp, mode="w+", shape=(COUNT, 11, 256, 256), dtype=np.float16)
                x = batch[key][frame[:, None] + np.arange(0, 41, 4)]
                assert x.dtype == np.uint8 and x.shape[-1] == 3
                rows = []
                for i, img in enumerate(x):
                    raw = np.stack([cv2.resize(v, (224, 224), interpolation=cv2.INTER_LINEAR) for v in img])
                    w = net.vision_disreg.encode_patches(ssl.encode_rgb_world(torch.from_numpy(raw))[1])
                    assert w.isfinite().all()
                    z[i] = w.half().cpu().numpy()
                    rows.append(
                        dict(
                            i=i,
                            episode=data["ids"][i],
                            start=data["starts"][i],
                            images=f.sha(raw),
                            actions=cmd[i].tolist(),
                        )
                    )
                z.flush()
                del z
                tmp.rename(file)
                save_json(
                    dest,
                    dict(
                        plan=lock, name=name, sha=file_digest(file), rows=rows, seconds=time.monotonic() - tic
                    ),
                )
                print(name, len(rows), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    run()
