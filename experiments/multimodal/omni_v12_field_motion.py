"""Measure conditional motion prediction under a photometric disturbance.

The previous frame is the sole color reference. Hold the motion target and
all trained weights fixed. Score the same observations with no disturbance.
"""

import base64
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import omni_v12_light_field as policy
from . import omni_v12_mass_wide as old
from .omni_v12_cache import file_digest, save_json

ROOT = old.OUT.parent / "field_motion"
CONDITIONS = ["clean", "exposure", "shadow"]
read = old.read


def transform(batch, kind):
    raw = []
    fixed = []
    notes = []
    for series in batch:
        earlier = series[2]
        image = series[4]
        frame = policy.change(image, kind)
        corrected, record = policy.anchor(frame, earlier)
        raw.append(frame)
        fixed.append(corrected)

        def err(u):
            return float(np.abs(image.astype(np.int16) - u).mean())

        notes.append(dict(**record, raw=err(frame), correction=err(corrected)))
    return np.stack([np.stack(raw), np.stack(fixed)]), notes


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(0.10)
    all_models, weights = old.old.load()
    keep = {k: v for k, v in all_models.items() if k.startswith("carry_")}
    assert list(keep) == ["carry_42", "carry_3072", "carry_3073"]
    specs = old.seq.files()
    p = old.OUT / "plan.json"
    parent = read(p)
    assert parent["code"] == file_digest(Path(old.__file__))
    assert parent["weights"] == weights and parent["groups"] == list(specs)
    assert parent["loader"] == file_digest(Path(old.seq.__file__))
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = dict(
        code=file_digest(Path(__file__)),
        transform=file_digest(Path(policy.__file__)),
        parent=file_digest(p),
        stressor=file_digest(Path(policy.previous.__file__)),
        weights={k: weights[k] for k in keep},
        groups=list(specs),
        conditions=CONDITIONS,
        criterion="Disjoint-sample global or smooth spatial correction, verifying on separate pixels. One RGB correction rule before each of the three shared nine-source Carry models on 25 recording groups. The prior observation from eight commands earlier is the reference. Input lighting changes only now. The unmodified future measurement remains the target. Compare paired spatial cross entropy with and without correction under exposure, retain unaltered predictions on clean images and test failure under a spatially varying shadow. No future images used in the estimator. All groups are development panels.",
    )
    path = ROOT / "plan.json"
    if not path.exists():
        save_json(path, cfg)
    assert read(path) == cfg
    lock = file_digest(path)
    for name, info in specs.items():
        dest = ROOT / (name + ".json")
        if dest.exists():
            assert read(dest)["plan"] == lock
            continue
        tic = time.monotonic()
        x, _, ids, hashes = old.seq.get(*info)
        ref = old.OUT / (name + ".json")
        prev = read(ref)
        assert prev["plan"] == cfg["parent"] and [r["id"] for r in prev["rows"]] == ids
        assert [r["images"] for r in prev["rows"]] == hashes
        records = {s: [] for s in CONDITIONS}
        predictions = []
        for i in range(0, len(x), 24):
            batch = np.stack([old.ref.method.resize(y) for y in x[i : i + 24]])
            for j, r in enumerate(batch):
                row = prev["rows"][i + j]
                assert all(row[k] == v for k, v in old.source.fields(r).items())
            past = torch.from_numpy(batch[:, 2].copy()).cuda().repeat(2, 1, 1, 1)
            valid = past.new_ones((len(past), 1), dtype=torch.float32)
            output = []
            for s in CONDITIONS:
                pair, notes = transform(batch, s)
                records[s].extend(notes)
                cur = torch.from_numpy(pair).flatten(0, 1).cuda()
                v = torch.stack([net(cur, past, valid) for net in keep.values()], 1)
                output.append(v.unflatten(0, (2, -1)).transpose(0, 1))
            predictions.append(torch.stack(output, 1).cpu())
        pred = torch.cat(predictions).contiguous().numpy().astype("<f4")
        assert pred.shape == (len(x), 3, 2, 3, 256)
        assert np.isfinite(pred).all() and np.allclose(pred.sum(-1), 1, atol=1e-5)
        other = np.frombuffer(base64.b64decode(prev["pred"]), dtype="<f4").reshape(len(x), 2, 6, 256)[
            :, 0, 1::2
        ]
        assert np.allclose(pred[:, 0, 0], other, rtol=1e-5, atol=2e-6)
        save_json(
            dest,
            dict(
                name=name,
                plan=lock,
                ref=file_digest(ref),
                rows=records,
                shape=list(pred.shape),
                pred=base64.b64encode(pred.tobytes()).decode("ascii"),
                elapsed=time.monotonic() - tic,
            ),
        )
        print(
            name,
            len(x),
            [sum(r["used"] for r in records[s]) for s in CONDITIONS],
            round(time.monotonic() - tic, 1),
            flush=True,
        )


if __name__ == "__main__":
    run()
